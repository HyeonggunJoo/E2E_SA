# E2E Secure Aggregation


Implementation of our AAAI 2027 paper: [End-to-End Secure Aggregation for Lightweight signSGD Federated Learning]

**Abstract:**  
Sign-based federated learning (FL) reduces uplink communication to one bit per parameter, but raw sign transmission still leaks sensitive information. We study secure aggregation for signSGD, where the target evaluation function is a nonlinear majority-vote (MV) polynomial rather than a linear sum. We propose an end-to-end framework that directly evaluates the MV polynomial, revealing only the final aggregated sign while hiding all intermediate values. Under an honest-majority assumption, the framework guarantees information-theoretic privacy against semi-honest adversaries. Moreover, by leveraging MDS-code-based decoding, it ensures exact recovery of the MV result under simultaneous user dropouts and corrupted share submissions within the designed decoding threshold. We also propose a hierarchical secure multiplication architecture, such that the proposed design enables single-round online execution with a tunable trade-off between offline storage and robustness. Compared with prior methods specialized for sign-based FL, it reduces per-user online communication by 87.2--97.4\% depending on the privacy threshold and the online interaction depth from six rounds to one, while preserving the target MV output.

---


## Requirements

This code was tested on the following environments:

* Python 3.9.12
* PyTorch 1.12.1 with CUDA 11.3
* Ubuntu 22.04 

You can install all necessary packages from requirements.txt

* Python3
* Pytorch
* Torchvision

```bash
pip install -r requirements.txt
```
## Experiments

Experiments are conducted on three image classification datasets: MNIST, FMNIST, and CIFAR-10 (automatically downloaded via torchvision).

### How to Run

* To run it on Python:

```
python E2E_secure_aggregation_main.py --lr 0.001 --epoch 2 --lrdecay 3 --local_bs 100 --dataset fmnist --frac 0.24 --iid 0  --seed 2025 
```
* Or to run it on Ubuntu: 
* ```cd``` to ```scripts/```

```bash
bash E2ESA.sh
```

* All parameters required for the experiment are described in ```options.py```. Please see the python file for a detailed description of the parameters.



## Acknowledgment

This project includes code originally developed by Ashwin R Jadhav
(https://github.com/AshwinRJ/Federated-Learning-PyTorch), released
under the MIT License.


## Citation

If you find this code useful, please cite:

```bibtex
@inproceedings{joo2027e2e,
  title     = {End-to-End Secure Aggregation for Lightweight signSGD Federated Learning},
  author    = {Joo, Hyeong-Gun and Hong, Songnam and Lee, Seunghwan and Noh, Jaesang and Shin, Dong-Joon},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
