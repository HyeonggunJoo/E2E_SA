#!/bin/bash
cd ../E2ESA_code

# For mnist and fmnist, epoch : 300 and lrdecay : 3
# For Cifar10, epoch : 1000 and lrdecay : 5


python E2E secure aggragation_main.py --lr 0.001 --epoch 300 --lrdecay 3 --local_bs 100 --dataset fmnist --frac 0.24 --iid 1  --seed 2025

