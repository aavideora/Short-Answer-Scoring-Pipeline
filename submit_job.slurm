#!/bin/bash
#SBATCH --job-name="roars_h200_exps"
#SBATCH --output="logs/%j.roars_exps.out"
#SBATCH --error="logs/%j.roars_exps.err"
#SBATCH --partition=gpuH200x8
#SBATCH --account=bhsw-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=512G
#SBATCH --time=24:00:00

cd /scratch/bhsw/sjhunjhunwala/ROARS-dataset
mkdir -p logs

./combined_data_experiment.sh
