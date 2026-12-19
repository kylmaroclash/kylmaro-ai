#!/bin/bash
# usage: run_exam.sh <exam.py arguments>   (inside WSL; GPU card 2)
export HSA_ENABLE_DXG_DETECTION=1 ROCR_VISIBLE_DEVICES=${EXAM_GPU:-1} TORCH_BLAS_PREFER_HIPBLASLT=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
cd /tmp
exec /opt/evolj-venv/bin/python -I /kylmaro-ai/training/exam.py "$@"
