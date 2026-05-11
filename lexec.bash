#!/bin/bash

#SBATCH --job-name=fatgan4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --constraint=a100_80
#SBATCH --time=11:59:00
#SBATCH --account=gg0302
#SBATCH --partition=gpu
#SBATCH --error=fatgan_error4.out
#SBATCH --output=fatgan_output4.out
#SBATCH --mem=64G

module load git
export PATH=/sw/spack-levante/git-2.43.7-2ofazl/bin:$PATH

# Force Python to ignore cached bytecode and recompile from source
export PYTHONDONTWRITEBYTECODE=1

# Reduce memory fragmentation (helps with large allocations)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Navigate to FatGAN directory (corrected path)
cd /work/gg0302/g260141/FatGAN/test/

# Clear any existing cache before running
rm -rf __pycache__

# Run FatGAN training using bart_env Python
srun /work/gg0302/g260141/BART/bart_env/bin/python3.10 FatGAN.py
