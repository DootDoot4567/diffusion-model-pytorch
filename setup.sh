#!/usr/bin/env bash
set -e

echo "Creating new Data directory"

mkdir data

echo "Downloading dataset from Kaggle..."

DATA_PATH=$(python3 - <<'PY'
import kagglehub
path = kagglehub.dataset_download("ebrahimelgazar/pixel-art")
print(path)
PY
)

cp -r "$DATA_PATH"/* data/

echo "Dataset downloaded to: $DATA_PATH"

if [ ! -f .env ]; then
  cp .env.example .env
fi

cat > .env <<EOF
DATA_PATH=$DATA_PATH
TRAIN_PATH=$DATA_PATH/train
TEST_PATH=$DATA_PATH/test
EOF

echo ".env created successfully."