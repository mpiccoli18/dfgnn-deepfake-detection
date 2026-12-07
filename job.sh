#!/bin/bash
#PBS -l select=1:ncpus=2:mem=32gb:ngpus=1:gpu_type=RTXPRO6000
#PBS -l walltime=6:00:00
#PBS -q shortGPUQ

module purge
module load Python/3.9.5-GCCcore-10.3.0

cd $PBS_O_WORKDIR

echo "[+] Installing dependencies..."

#pip install torch torchvision numpy pandas scikit-learn tqdm gdown Pillow facenet-pytorch opencv-python

echo "[+] Preparing FaceForensics++ dataset..."

#python ./tools/pixelDiff.py

echo "[+] Training DFGNN with Vul2Image data..."

python ./code/train_dfgnn_vul2image.py

echo "[+] Finishing detecting deepfakes!"

echo "[+] Finished the entire work"