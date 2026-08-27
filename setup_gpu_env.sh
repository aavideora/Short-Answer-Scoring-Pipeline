#!/bin/bash
echo "=========================================================================="
echo " Initializing Environment on GPU Node: $(hostname)"
echo "=========================================================================="

if [ -f "/sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh" ]; then
    source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
else
    echo "ERROR: Miniforge Conda path not found."
    return 1 2>/dev/null || exit 1
fi

echo "Activating 'roars-judge' Conda environment..."
conda activate roars-judge

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
set +o histexpand

echo "Running environment sanity check..."
python -c '
import torch, vllm, openai, pandas, sklearn
print(f"--> CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"--> Target GPU: {torch.cuda.get_device_name(0)}")
print("--> Core Libraries Loaded Successfully!")
'

echo "=========================================================================="
echo " ENVIRONMENT READY FOR EXPERIMENTS!"
echo "=========================================================================="
