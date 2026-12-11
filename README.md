# Food-101 Multi-GPU Training & Automated Retraining Pipeline (`FA23-BCS-051`)

CSC334 (Parallel and Distributed Computing) Assignment 2 — **MUHAMMAD AAYAN DAR (`FA23-BCS-051`)**.

## Repository Structure

```text
config/FA23-BCS-051.json   # Student config, seed (172398733), split fractions, repo metadata
split.py                   # Deterministic stratified Food-101 splitter (70% train / 20% test / 10% reserved)
data/                      # Batch CSV trigger directory for automated retraining
kaggle/
  train.py                 # PyTorch DDP multi-GPU (T4 x2) initial + incremental training script
  kernel-metadata.json     # Kaggle kernel configuration (NvidiaTeslaT4, internet enabled)
app/
  main.py                  # FastAPI service (/accuracy, /predict, /health)
  requirements.txt         # Inference dependencies
scripts/
  jenkins_build.sh         # Automated Jenkins retraining & accuracy-gated deployment script
Dockerfile                 # CPU PyTorch container for FastAPI inference
```

## Part I: Stratified Split & Multi-GPU Training

Generate deterministic `train.txt` and `test.txt` locally:

```bash
python split.py config/FA23-BCS-051.json /path/to/food-101
```

On Kaggle (`GPU T4 x2`), `kaggle/train.py` runs PyTorch `DistributedDataParallel` (`nccl`) across 2 GPUs with mixed precision (`torch.amp`):
- **Initial run** (no checkpoint): benchmarks 1 GPU vs 2 GPUs for 1 epoch, trains ResNet-50 for 18 epochs on `train.txt`, evaluates Top-1 accuracy on `test.txt`, and outputs `model.pt`, `metrics.json`, and `benchmark.json`.
- **Retrain run** (checkpoint exists): loads `model.pt` and trains for 5 epochs on the new batch CSV + 30,000 samples from `train.txt`, preserving initial `gpus` and `train minutes` in `metrics.json`.

## Part II: Serving & Automated Jenkins Pipeline

Build and run the inference container:

```bash
docker build -t aayan123456/fa23-bcs-051-food101:latest .
docker run -d --name food101-app --restart always -p 8000:8000 aayan123456/fa23-bcs-051-food101:latest
```

### API Endpoints

- `GET /accuracy` — returns `metrics.json` (`accuracy`, `model_version`, `trained_on batch`, `gpus`, `train minutes`, `student_id`).
- `POST /predict` — accepts multipart form field `image` and returns `{"label": "<class>", "confidence": <float>}`.

When a batch CSV is pushed to `data/`, Jenkins triggers via GitHub webhook, versions the private Kaggle batch dataset, runs `kaggle/train.py` on `T4 x2`, compares new test accuracy against the live `/accuracy` endpoint, and deploys the updated Docker image if accuracy improves (`model deployed`) or skips deployment (`model rejected`).
