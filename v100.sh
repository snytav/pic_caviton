#!/bin/sh

#PBS -q a6500g10q
#PBS -l select=1:ngpus=1:ncpus=1:mem=32G
#PBS -l walltime=24:00:00
#PBS -j oe

cd $PBS_O_WORKDIR
/usr/bin/nvidia-smi -L
echo
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -lineinfo -Xcompiler -fopenmp \
  $(mpicxx -show | tr ' ' '\n' | grep '^-I') -I/usr/local/cuda/include \
  -c src/pic.cu -o src/pic.o

mpicxx -o pic src/pic.o -L/usr/local/cuda/lib64 -lcufft -lcudart

mpirun -np 1 ./pic configs/v100_prod.cfg

