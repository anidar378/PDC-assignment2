"""Local unit tests for config, split.py, train.py helpers, and FastAPI app."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image
from torchvision import models

import split as split_mod
from kaggle.train import parse_batch_csv


class TestAssignment2Local(unittest.TestCase):
    def test_config_schema(self):
        cfg = json.loads(Path("config/FA23-BCS-051.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["student_id"], "FA23-BCS-051")
        self.assertEqual(cfg["seed"], 172398733)
        self.assertEqual(cfg["train_frac"], 0.7)
        self.assertEqual(cfg["test_frac"], 0.2)
        self.assertEqual(cfg["reserved_frac"], 0.1)

    def test_split_determinism_and_disjointness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / "meta"
            meta.mkdir()
            classes = [f"class_{i:03d}" for i in range(101)]
            (meta / "classes.txt").write_text("\n".join(classes), encoding="utf-8")
            tr_lines, te_lines = [], []
            for c in classes:
                for k in range(10):
                    line = f"{c}/{1000 + k}"
                    (tr_lines if k < 7 else te_lines).append(line)
            (meta / "train.txt").write_text("\n".join(tr_lines), encoding="utf-8")
            (meta / "test.txt").write_text("\n".join(te_lines), encoding="utf-8")

            tr1, te1, res1 = split_mod.split(172398733, root, 0.70, 0.20)
            tr2, te2, res2 = split_mod.split(172398733, root, 0.70, 0.20)
            self.assertEqual((tr1, te1, res1), (tr2, te2, res2))
            self.assertEqual(len(tr1), 707)
            self.assertEqual(len(te1), 202)
            self.assertEqual(len(res1), 101)
            self.assertEqual(len(set(tr1) | set(te1) | set(res1)), 1010)

    def test_parse_batch_csv_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "batch_01.csv"
            csv_path.write_text(
                "image_id,label\n"
                "apple_pie/1005649,apple_pie\n"
                "apple_pie/1005650.jpg,apple_pie\n"
                "1005651,pizza\n",
                encoding="utf-8",
            )
            c2i = {"apple_pie": 0, "pizza": 1}
            rows = parse_batch_csv(csv_path, c2i)
            self.assertEqual(
                rows,
                [
                    ("apple_pie/1005649", 0),
                    ("apple_pie/1005650", 0),
                    ("pizza/1005651", 1),
                ],
            )

    def test_fastapi_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            classes = [f"food_{i:03d}" for i in range(101)]
            model = models.resnet50(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(classes))
            model_path = tmp_dir / "model.pt"
            torch.save(
                {
                    "arch": "resnet50",
                    "num_classes": 101,
                    "classes": classes,
                    "state_dict": model.state_dict(),
                    "initial_gpus": 2,
                    "initial_train_minutes": 42.5,
                },
                model_path,
            )
            metrics = {
                "accuracy": 0.8123,
                "model_version": "build-1",
                "trained_on batch": "none",
                "gpus": 2,
                "train minutes": 42.5,
                "student_id": "FA23-BCS-051",
            }
            metrics_path = tmp_dir / "metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

            os.environ["MODEL_PATH"] = str(model_path)
            os.environ["METRICS_PATH"] = str(metrics_path)

            import importlib
            import app.main as app_main

            importlib.reload(app_main)
            with TestClient(app_main.app) as client:
                r_acc = client.get("/accuracy")
                self.assertEqual(r_acc.status_code, 200)
                self.assertEqual(r_acc.json(), metrics)

                img = Image.new("RGB", (256, 256), color=(180, 90, 40))
                buf = io.BytesIO()
                img.save(buf, format="JPEG")
                buf.seek(0)
                r_pred = client.post(
                    "/predict",
                    files={"image": ("sample.jpg", buf, "image/jpeg")},
                )
                self.assertEqual(r_pred.status_code, 200)
                body = r_pred.json()
                self.assertIn(body["label"], classes)
                self.assertGreaterEqual(body["confidence"], 0.0)
                self.assertLessEqual(body["confidence"], 1.0)


if __name__ == "__main__":
    unittest.main()
