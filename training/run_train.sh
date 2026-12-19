#!/bin/bash
# usage: run_train.sh <config.json> <run name> [train.py options]   (inside WSL)
# Learner on GPU card 1 (ROCR 0); train.py starts the actors on card 2 (config actor_gpu).
export HSA_ENABLE_DXG_DETECTION=1 ROCR_VISIBLE_DEVICES=0 TORCH_BLAS_PREFER_HIPBLASLT=1 PYTHONUNBUFFERED=1
cd /tmp
exec /opt/evolj-venv/bin/python -I /kylmaro-ai/training/train.py "$@"
