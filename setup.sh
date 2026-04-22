#!/usr/bin/env bash
set -e

echo "Creating new Data/ directory"

mkdir -p data
mkdir -p data/plots

echo "Downloading dataset from Kaggle..."

DATA_PATH=$(python3 - <<'PY' | tail -n 1
import kagglehub
path = kagglehub.dataset_download("ebrahimelgazar/pixel-art")
print(path)
PY
)

echo "Dataset downloaded to: $DATA_PATH"
echo "Copying dataset into repo data directory..."

cp -r "$DATA_PATH"/. data/

cat > .env <<EOF
PATH_TO_NUMPY_IMGS=$PWD/data/sprites.npy
PATH_TO_NUMPY_CLASS=$PWD/data/sprites_labels.npy
PATH_TO_CSV_CLASS=$PWD/data/labels.csv
PATH_TO_JPG_IMGS=$PWD/data/images
EOF

echo ".env created successfully"
echo "Setup is complete"