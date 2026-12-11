#!/usr/bin/env bash
set -euo pipefail

KAGGLE_USER="muhammadaayandar"
BATCH_DATASET="${KAGGLE_USER}/fa23-bcs-051-batches"
CKPT_DATASET="${KAGGLE_USER}/fa23-bcs-051-checkpoints"
KERNEL_SLUG="${KAGGLE_USER}/fa23-bcs-051-food101-train"
DOCKER_REPO="${DOCKERHUB_USER:-aayan123456}/fa23-bcs-051-food101"
APP_URL="${APP_URL:-http://127.0.0.1:8000}"
BUILD_NUM="${BUILD_NUMBER:-1}"

# 1. Check whether any batch file in data/ changed in the latest commit
if ! git rev-parse --verify HEAD~1 >/dev/null 2>&1; then
    echo "No parent commit (HEAD~1); skipping batch retrain."
    exit 0
fi

CHANGED_DATA=$(git diff --name-only HEAD~1 HEAD -- data/ | grep -E '\.csv$' || true)
if [ -z "$CHANGED_DATA" ]; then
    echo "No batch CSV changed in data/. Exiting cleanly."
    exit 0
fi

BATCH_PATH=$(echo "$CHANGED_DATA" | tail -n 1)
BATCH_FILE=$(basename "$BATCH_PATH")
BATCH_NAME="${BATCH_FILE%.csv}"
echo "Detected batch change: $BATCH_PATH (batch=$BATCH_NAME, build=$BUILD_NUM)"

# 2. Upload batch CSV + build_meta.json as a new version of the private Kaggle batch dataset
STAGE_BATCH="/tmp/kaggle_batch_${BUILD_NUM}"
rm -rf "$STAGE_BATCH"
mkdir -p "$STAGE_BATCH"
cp "$BATCH_PATH" "$STAGE_BATCH/$BATCH_FILE"

cat > "$STAGE_BATCH/dataset-metadata.json" <<EOF
{
  "title": "fa23-bcs-051-batches",
  "id": "${BATCH_DATASET}",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

cat > "$STAGE_BATCH/build_meta.json" <<EOF
{
  "model_version": "build-${BUILD_NUM}",
  "batch_file": "${BATCH_FILE}",
  "batch_name": "${BATCH_NAME}"
}
EOF

kaggle datasets version -p "$STAGE_BATCH" -m "Build ${BUILD_NUM}: ${BATCH_NAME}" --dir-mode zip

echo "Waiting for Kaggle batch dataset to become ready..."
for i in $(seq 1 40); do
    STATUS=$(kaggle datasets status "$BATCH_DATASET" 2>&1 || true)
    echo "  Dataset status ($i): $STATUS"
    if echo "$STATUS" | grep -qi "ready"; then
        break
    fi
    if [ "$i" -eq 40 ]; then
        echo "Timed out waiting for batch dataset."
        exit 1
    fi
    sleep 15
done

# 3. Push Kaggle kernel (T4 x2)
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# 4. Poll kaggle kernels status (40-minute timeout = 80 * 30s)
echo "Polling Kaggle kernel status (40-minute timeout)..."
for i in $(seq 1 80); do
    KSTATUS=$(kaggle kernels status "$KERNEL_SLUG" 2>&1 || true)
    echo "  Kernel status ($i/80): $KSTATUS"
    if echo "$KSTATUS" | grep -qi "complete"; then
        break
    fi
    if echo "$KSTATUS" | grep -qiE "error|cancel"; then
        echo "Kaggle kernel failed: $KSTATUS"
        exit 1
    fi
    if [ "$i" -eq 80 ]; then
        echo "Kaggle kernel timed out after 40 minutes."
        exit 1
    fi
    sleep 30
done

# 5. Download model.pt and metrics.json
rm -rf ./kaggle_out
mkdir -p ./kaggle_out
kaggle kernels output "$KERNEL_SLUG" -p ./kaggle_out

if [ ! -f "./kaggle_out/model.pt" ] || [ ! -f "./kaggle_out/metrics.json" ]; then
    echo "Missing model.pt or metrics.json in Kaggle output."
    exit 1
fi

cp ./kaggle_out/model.pt ./model.pt
cp ./kaggle_out/metrics.json ./metrics.json

# 6. Deployment Gate: compare new accuracy vs live app accuracy
CUR_ACC=$(curl -sf --max-time 5 "${APP_URL}/accuracy" | python3 -c "import sys,json; print(float(json.load(sys.stdin).get('accuracy', 0.0)))" 2>/dev/null || echo "0.0")
NEW_ACC=$(python3 -c "import json; print(float(json.load(open('metrics.json'))['accuracy']))")
echo "Accuracy comparison: current=${CUR_ACC}, new=${NEW_ACC}"

IS_HIGHER=$(python3 -c "print('1' if float('${NEW_ACC}') > float('${CUR_ACC}') else '0')")
if [ "$IS_HIGHER" = "1" ]; then
    echo "New model improved accuracy. Updating checkpoint dataset and deploying..."
    STAGE_CKPT="/tmp/kaggle_ckpt_${BUILD_NUM}"
    rm -rf "$STAGE_CKPT"
    mkdir -p "$STAGE_CKPT"
    cp ./model.pt "$STAGE_CKPT/model.pt"
    cat > "$STAGE_CKPT/dataset-metadata.json" <<EOF
{
  "title": "fa23-bcs-051-checkpoints",
  "id": "${CKPT_DATASET}",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF
    kaggle datasets version -p "$STAGE_CKPT" -m "Build ${BUILD_NUM}: acc=${NEW_ACC}" --dir-mode zip
    for i in $(seq 1 40); do
        CSTATUS=$(kaggle datasets status "$CKPT_DATASET" 2>&1 || true)
        if echo "$CSTATUS" | grep -qi "ready"; then
            break
        fi
        sleep 15
    done

    echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
    docker build -t "${DOCKER_REPO}:latest" -t "${DOCKER_REPO}:build-${BUILD_NUM}" .
    docker push "${DOCKER_REPO}:latest"
    docker push "${DOCKER_REPO}:build-${BUILD_NUM}"

    docker rm -f food101-app || true
    docker run -d --name food101-app --restart always -p 8000:8000 "${DOCKER_REPO}:build-${BUILD_NUM}"
    echo "model deployed"
else
    echo "model rejected"
    exit 0
fi
