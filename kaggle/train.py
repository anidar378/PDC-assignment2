"""Food-101 multi-GPU training and incremental retraining script for Kaggle T4 x2.

Modes:
1. Initial full training (no model.pt in checkpoint dataset):
   - Runs a 1-epoch 1-GPU vs 2-GPU benchmark for speedup reporting.
   - Fine-tunes ImageNet-pretrained ResNet-50 on train.txt (70,700 images) for 18 epochs.
   - Evaluates Top-1 accuracy on test.txt (20,200 images).
   - Writes model.pt, metrics.json ("trained_on batch": "none"), and benchmark.json.

2. Incremental retraining (model.pt exists in checkpoint dataset):
   - Loads model.pt and preserves initial_gpus and initial_train_minutes.
   - Trains for 5 epochs on the latest batch CSV + 30,000 random samples from train.txt.
   - Evaluates Top-1 accuracy on test.txt and writes updated model.pt and metrics.json.
"""

import csv
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import models, transforms

STUDENT_ID = "FA23-BCS-051"
SEED = 172398733
TRAIN_FRAC = 0.70
TEST_FRAC = 0.20
ARCH = "resnet50"

INITIAL_EPOCHS = 18
RETRAIN_EPOCHS = 5
RETRAIN_SAMPLE_SIZE = 30000
GLOBAL_BATCH_SIZE = 256
NUM_WORKERS = 4


def find_food101_root(input_root=Path("/kaggle/input")):
    """Locate the Food-101 directory containing meta/classes.txt and images/."""
    for p in input_root.rglob("classes.txt"):
        if p.parent.name == "meta":
            candidate = p.parent.parent
            if (candidate / "images").is_dir():
                return candidate
    raise FileNotFoundError(f"Could not locate Food-101 root under {input_root}")


def split_food101(seed, food_dir, tr=0.70, te=0.20):
    """Exact deterministic split matching Appendix A (split.py)."""
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]
        test += ids[a:b]
        reserved += ids[b:]
    return sorted(classes), train, test


def find_checkpoint(input_root=Path("/kaggle/input")):
    """Locate existing model.pt in the checkpoint dataset if present."""
    for p in input_root.rglob("model.pt"):
        return p
    return None


def find_batch_info(input_root=Path("/kaggle/input")):
    """Read build_meta.json or latest CSV from the batch dataset."""
    meta_files = list(input_root.rglob("build_meta.json"))
    model_version = "build-1"
    batch_csv = None
    batch_name = "none"

    if meta_files:
        meta = json.loads(meta_files[0].read_text())
        model_version = meta.get("model_version", "build-1")
        batch_name = meta.get("batch_name", "none")
        target_name = meta.get("batch_file")
        if target_name:
            candidate = meta_files[0].parent / target_name
            if candidate.is_file():
                batch_csv = candidate

    if batch_csv is None:
        csvs = sorted(
            p for p in input_root.rglob("*.csv")
            if "food-101" not in str(p).lower()
        )
        if csvs:
            batch_csv = csvs[-1]
            batch_name = batch_csv.stem

    return model_version, batch_csv, batch_name


def parse_batch_csv(csv_path, class_to_idx):
    """Parse batch CSV (columns: image_id,label) into (rel_path, label_idx) pairs."""
    samples = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row["image_id"].strip()
            label = row["label"].strip()
            if img_id.endswith(".jpg"):
                img_id = img_id[:-4]
            if "/" not in img_id:
                img_id = f"{label}/{img_id}"
            if label in class_to_idx:
                samples.append((img_id, class_to_idx[label]))
    return samples


class Food101Dataset(Dataset):
    """Dataset backed by Food-101 image paths and integer class labels."""

    def __init__(self, images_dir, samples, transform=None):
        self.images_dir = Path(images_dir)
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rel_id, label_idx = self.samples[idx]
        img_path = self.images_dir / f"{rel_id}.jpg"
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform:
                img = self.transform(img)
        return img, label_idx


def build_transforms():
    """Return train and evaluation torchvision transforms."""
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, eval_tf


def create_model(num_classes, pretrained=True):
    """Instantiate ResNet-50 classifier."""
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    """Train for one epoch with mixed precision."""
    model.train()
    total_loss = 0.0
    total_items = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * targets.size(0)
        total_items += targets.size(0)
    return total_loss / max(total_items, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate top-1 accuracy on a single device or DDP rank."""
    model.eval()
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
    return correct, total


def benchmark_single_gpu(images_dir, train_samples, num_classes, batch_size):
    """Run 1 epoch on 1 GPU to measure baseline epoch time for speedup analysis."""
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    train_tf, _ = build_transforms()
    ds = Food101Dataset(images_dir, train_samples, transform=train_tf)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
    )
    model = create_model(num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    train_one_epoch(model, loader, criterion, optimizer, scaler, device)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    del model, optimizer, scaler, loader, ds
    torch.cuda.empty_cache()
    print(f"[Benchmark] 1 GPU 1 epoch: {elapsed:.2f}s")
    return elapsed


def ddp_worker(rank, world_size, cfg):
    """Worker process for DDP multi-GPU training and evaluation."""
    is_ddp = world_size > 1
    if is_ddp:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29501"
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(SEED + rank)

    train_tf, eval_tf = build_transforms()
    train_ds = Food101Dataset(cfg["images_dir"], cfg["train_samples"], transform=train_tf)
    test_ds = Food101Dataset(cfg["images_dir"], cfg["test_samples"], transform=eval_tf)

    per_gpu_batch = max(16, GLOBAL_BATCH_SIZE // world_size)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED) if is_ddp else None
    test_sampler = DistributedSampler(test_ds, num_replicas=world_size, rank=rank, shuffle=False) if is_ddp else None

    train_loader = DataLoader(
        train_ds, batch_size=per_gpu_batch, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=per_gpu_batch, shuffle=False,
        sampler=test_sampler, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
    )

    model = create_model(len(cfg["classes"]), pretrained=(not cfg["retrain"]))
    if cfg["retrain"]:
        ckpt = torch.load(cfg["ckpt_path"], map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    if is_ddp:
        model = DDP(model, device_ids=[rank])

    epochs = cfg["epochs"]
    lr = 1e-4 if cfg["retrain"] else 3e-4
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    epoch_times = []
    train_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(ep)
        torch.cuda.synchronize(device)
        ep_t0 = time.perf_counter()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        torch.cuda.synchronize(device)
        ep_sec = time.perf_counter() - ep_t0
        epoch_times.append(ep_sec)
        scheduler.step()
        if rank == 0:
            print(f"Epoch {ep:02d}/{epochs} | loss={loss:.4f} | time={ep_sec:.2f}s")

    total_train_minutes = (time.perf_counter() - train_start) / 60.0

    # Evaluate on test.txt across all GPUs
    correct, total = evaluate(model, test_loader, device)
    if is_ddp:
        stats = torch.tensor([correct, total], dtype=torch.long, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        correct, total = int(stats[0].item()), int(stats[1].item())

    accuracy = round(correct / max(total, 1), 4)

    if rank == 0:
        raw_model = model.module if is_ddp else model
        initial_gpus = cfg["initial_gpus"] if cfg["retrain"] else world_size
        initial_train_minutes = cfg["initial_train_minutes"] if cfg["retrain"] else round(total_train_minutes, 2)

        out_dir = Path("/kaggle/working")
        out_dir.mkdir(parents=True, exist_ok=True)

        torch.save({
            "arch": ARCH,
            "num_classes": len(cfg["classes"]),
            "classes": cfg["classes"],
            "state_dict": raw_model.state_dict(),
            "initial_gpus": initial_gpus,
            "initial_train_minutes": initial_train_minutes,
        }, out_dir / "model.pt")

        metrics = {
            "accuracy": accuracy,
            "model_version": cfg["model_version"],
            "trained_on batch": cfg["trained_on_batch"],
            "gpus": initial_gpus,
            "train minutes": initial_train_minutes,
            "student_id": STUDENT_ID,
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print("Final metrics.json:", json.dumps(metrics))

        if not cfg["retrain"] and cfg.get("gpu1_epoch_sec"):
            avg_multi_sec = sum(epoch_times) / len(epoch_times)
            speedup = cfg["gpu1_epoch_sec"] / avg_multi_sec
            bench = {
                "gpus": world_size,
                "global_batch_size": GLOBAL_BATCH_SIZE,
                "gpu1_epoch_sec": round(cfg["gpu1_epoch_sec"], 2),
                "gpu2_avg_epoch_sec": round(avg_multi_sec, 2),
                "gpu2_epoch_times_sec": [round(t, 2) for t in epoch_times],
                "speedup": round(speedup, 3),
                "efficiency_pct": round((speedup / world_size) * 100.0, 2),
            }
            (out_dir / "benchmark.json").write_text(json.dumps(bench, indent=2))
            print("Speedup benchmark:", json.dumps(bench))

    if is_ddp:
        dist.destroy_process_group()


def main():
    gpu_count = torch.cuda.device_count()
    print(f"Detected GPUs: {gpu_count}")
    for i in range(gpu_count):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    if gpu_count == 0:
        raise RuntimeError("No CUDA GPUs detected. Ensure T4 x2 accelerator is enabled.")

    food_dir = find_food101_root()
    images_dir = food_dir / "images"
    classes, train_ids, test_ids = split_food101(SEED, food_dir, TRAIN_FRAC, TEST_FRAC)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    work_dir = Path("/kaggle/working")
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "train.txt").write_text("\n".join(train_ids))
    (work_dir / "test.txt").write_text("\n".join(test_ids))
    print(f"Split complete: classes={len(classes)}, train={len(train_ids)}, test={len(test_ids)}")

    all_train_samples = [(img_id, class_to_idx[img_id.split("/")[0]]) for img_id in train_ids]
    test_samples = [(img_id, class_to_idx[img_id.split("/")[0]]) for img_id in test_ids]

    ckpt_path = find_checkpoint()
    model_version, batch_csv, batch_name = find_batch_info()

    if ckpt_path is None:
        print("=== Mode: INITIAL FULL TRAINING ===")
        gpu1_sec = benchmark_single_gpu(images_dir, all_train_samples, len(classes), GLOBAL_BATCH_SIZE)
        cfg = {
            "retrain": False,
            "ckpt_path": None,
            "images_dir": str(images_dir),
            "classes": classes,
            "train_samples": all_train_samples,
            "test_samples": test_samples,
            "epochs": INITIAL_EPOCHS,
            "model_version": model_version,
            "trained_on_batch": "none",
            "initial_gpus": gpu_count,
            "initial_train_minutes": 0.0,
            "gpu1_epoch_sec": gpu1_sec,
        }
    else:
        print(f"=== Mode: INCREMENTAL RETRAINING (ckpt={ckpt_path}, batch={batch_csv}) ===")
        ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        initial_gpus = int(ckpt_meta.get("initial_gpus", gpu_count))
        initial_train_minutes = float(ckpt_meta.get("initial_train_minutes", 0.0))
        del ckpt_meta

        rng = random.Random(SEED + len(batch_name))
        sampled_train = rng.sample(all_train_samples, min(RETRAIN_SAMPLE_SIZE, len(all_train_samples)))
        batch_samples = parse_batch_csv(batch_csv, class_to_idx) if batch_csv else []
        print(f"Retrain samples: batch={len(batch_samples)} + train_sample={len(sampled_train)}")

        cfg = {
            "retrain": True,
            "ckpt_path": str(ckpt_path),
            "images_dir": str(images_dir),
            "classes": classes,
            "train_samples": batch_samples + sampled_train,
            "test_samples": test_samples,
            "epochs": RETRAIN_EPOCHS,
            "model_version": model_version,
            "trained_on_batch": batch_name if batch_csv else "none",
            "initial_gpus": initial_gpus,
            "initial_train_minutes": initial_train_minutes,
            "gpu1_epoch_sec": None,
        }

    if gpu_count > 1:
        mp.spawn(ddp_worker, args=(gpu_count, cfg), nprocs=gpu_count, join=True)
    else:
        ddp_worker(0, 1, cfg)


if __name__ == "__main__":
    main()
