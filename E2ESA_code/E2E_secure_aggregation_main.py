#The codes are based on Ubuntu 18.04 with Python 3.9.12 and Pytorch 1.12.1

import os
import copy
import time
import pickle
import numpy as np
from tqdm import tqdm
from options import args_parser
import torch

import sys

sys.path.append('./drive/My Drive/federated_learning')

from update import LocalUpdate, test_inference, DatasetSplit
from model import MLP, CNNMnist, CNNFashion_Mnist, CNNCifar, VGGCifar
from utils1 import *
#from resnet import *
import csv
import os



def sign_with_zero_as_one(tensor):
    sign_tensor = torch.sign(tensor)
    sign_tensor[sign_tensor == 0] = 1  
    return sign_tensor

def majority_vote(w):
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.sign(w_avg[key])
    return w_avg

def majority_vote_sign_grads(sign_grads_list): # majority vote sign(0)=0
    sign_grads_avg = copy.deepcopy(sign_grads_list[0])
    for key in sign_grads_avg.keys():
        for i in range(1, len(sign_grads_list)):
            sign_grads_avg[key] += sign_grads_list[i][key]
        sign_grads_avg[key] = torch.sign(sign_grads_avg[key]) 
    return sign_grads_avg

def majority_vote_sign_grads1(sign_grads_list): # majority vote sign(0)=1
    sign_grads_avg = copy.deepcopy(sign_grads_list[0])
    for key in sign_grads_avg.keys():
        for i in range(1, len(sign_grads_list)):
            sign_grads_avg[key] += sign_grads_list[i][key]
        sign_grads_avg[key] = sign_with_zero_as_one(sign_grads_avg[key]) 
    return sign_grads_avg

if __name__ == '__main__':

    args = args_parser()

    start_time = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    path_project = os.path.abspath('..')

    exp_details(args)
    gpu_number = args.gpu_number
    device = torch.device(f'cuda:{gpu_number}' if args.gpu else 'cpu')

    train_dataset, test_dataset, user_groups = get_dataset(args)

    if args.model == 'cnn':
        if args.dataset == 'mnist':
            global_model = CNNMnist(args=args)

        elif args.dataset == 'fmnist':
            global_model = CNNFashion_Mnist(args=args)

        elif args.dataset == 'cifar':

            if args.detail_model == 'simplecnn':
                global_model = CNNCifar(args=args)
            elif args.detail_model == 'vgg':
                global_model = VGGCifar()


    elif args.model == 'MLP':
        img_size = train_dataset[0][0].shape
        len_in = 1
        for x in img_size:
            global_model = MLP(dim_in=len_in, dim_hidden=64, dim_out=args.num_classes)

    else:
        exit('Error: unrecognized model')

    global_model.to(device)
    global_model.train()
    print(global_model)

    global_weights = global_model.state_dict()

    train_loss, train_accuracy = [], []
    final_test_acc = []
    print_every = 2
    val_loss_pre, counter = 0, 0

    for epoch in tqdm(range(args.epochs)):

        local_weights, local_losses = [], []
        sign_grads_list = []
        print(f'\n | Global Training Round : {epoch + 1} | \n')

        global_model.train()

        m = max(int(args.frac * args.num_users), 1)

        idxs_users = np.random.choice(range(args.num_users), m, replace=False)

        n = int(m * args.attack_ratio) 
        attack_users = np.random.choice(idxs_users, n, replace=False)

        loss_on_public = []
        entropy_on_public = []
        global_weights_rep = copy.deepcopy(global_model.state_dict())

                
        k = 1  # number of subgroup
        subgroups = np.array_split(idxs_users, k)

        for subgroup in subgroups:
            subgroup_sign_grads = []

            for idx in subgroup:

                if idx in attack_users and args.data_poison:
                    local_model = LocalUpdate(args=args, dataset=train_dataset, idxs=user_groups[idx], data_poison=True, idx=idx)
                else:
                    local_model = LocalUpdate(args=args, dataset=train_dataset, idxs=user_groups[idx], data_poison=False, idx=idx)

                _, signgrad, loss = local_model.update_weights(
                    model=copy.deepcopy(global_model), global_round=epoch
                )

                subgroup_sign_grads.append(signgrad)
                local_losses.append(copy.deepcopy(loss))

            # intra-subgroup majority vote
            subgroup_sign_grad = majority_vote_sign_grads1(subgroup_sign_grads)
            sign_grads_list.append(subgroup_sign_grad)

        # inter-subgroup majority vote (final majority vote)
        global_sign_grad = majority_vote_sign_grads1(sign_grads_list)

        # Update global weights using the sign of the gradient
        for name, param in global_model.named_parameters():
            if name in global_sign_grad:
                param.data.add_(global_sign_grad[name], alpha=-args.lr)

        loss_avg = sum(local_losses) / len(local_losses)  

        train_loss.append(loss_avg)

        list_acc, list_loss = [], []
        global_model.eval()

        for c in range(args.num_users):
            if c in attack_users and args.data_poison:
                local_model = LocalUpdate(args=args, dataset=train_dataset,
                                          idxs=user_groups[c], data_poison=True, idx=c)
            else:
                local_model = LocalUpdate(args=args, dataset=train_dataset,
                                          idxs=user_groups[c], data_poison=False, idx=c)

            acc, loss = local_model.inference(model=global_model)
            list_acc.append(acc)
            list_loss.append(loss)
        train_test_acc = sum(list_acc) / len(list_acc)
        train_accuracy.append(train_test_acc)

        if (epoch + 1) % 1 == 0:
            print(f' \nAvg Training Stats after {epoch + 1} global rounds:')
            print(f'Training Loss : {np.mean(np.array(train_loss))}')
            print('Train Accuracy: {:.2f}% \n'.format(100 * train_accuracy[-1]))

        test_acc, test_loss, _ = test_inference(args, global_model, test_dataset)
        print('Test Accuracy: {:.2f}% \n'.format(100 * test_acc))
        final_test_acc.append(test_acc)

    print(f' \n Results after {args.epochs} global rounds of training:')

    # Averaging test accuarcy across device which has each test data inside
    print("|---- Avg testing Accuracy across each device's data: {:.2f}%".format(100 * train_accuracy[-1]))

    for i in range(len(train_accuracy)):
        print("|----{}th round Final Training Accuracy : {:.2f}%".format(i, 100 * train_accuracy[i]))

    # Final test accuarcy for global test dataset.
    print("|----Final Test Accuracy: {:.2f}%".format(100 * test_acc))

    for i in range(len(final_test_acc)):
        print("|----{}th round Final Test Accuracy : {:.2f}%".format(i, 100 * final_test_acc[i]))

    exp_details(args)

    print('\n Total Run Time: {0:0.4f}'.format(time.time() - start_time))

    if args.data_poison:
        attack_type = 'data'
    elif args.model_poison:
        attack_type = 'model'
        model_scale = '_scale_' + str(args.model_poison_scale)
        attack_type += model_scale
    else:
        attack_type = 'no_attack'

    file_n = f'E2E SA_subg(k)_{k}_size__B_{args.local_bs}_{args.dataset}_lr_{args.lr}_lrd_{args.lrdecay}_ep_{args.local_ep}_C_{args.frac}.csv'

    f = open(file_n, 'w', encoding='utf-8', newline='')
    wr = csv.writer(f)
    for i in range((len(final_test_acc))):
        wr.writerow([i + 1, final_test_acc[i] * 100])

    f.close()












