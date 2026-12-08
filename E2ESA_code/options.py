import argparse



# Reference
# The original backbone code comes from
# https://github.com/AshwinRJ/Federated-Learning-PyTorch/tree/master/src


import argparse


def args_parser():
    parser = argparse.ArgumentParser()

    # Training parameter
    parser.add_argument('--epochs', type=int, default=300,
                        help="number of training rounds")
    parser.add_argument('--num_users', type=int, default=100,
                        help="number of users: K")
    parser.add_argument('--frac', type=float, default=0.2,
                        help='the fraction of clients: C')
    parser.add_argument('--local_ep', type=int, default=1,
                        help="number of local epochs: E")
    parser.add_argument('--local_bs', type=int, default=100,
                        help="local batch size: B")
    parser.add_argument('--lr', type=float, default=0.01,
                        help='learning rate')
    parser.add_argument('--lrdecay',type=float, default=1000, help="Learning rate decay every nth epoch")
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD momentum (default: 0.9)')    

    # Other arguments
    parser.add_argument('--dataset', type=str, default='cifar', help="name \
                        of dataset: choose mnist or fmnist or cifar")
    parser.add_argument('--seed', type=int, default=2025, help='random seed')
    parser.add_argument('--gpu', default=True, help="To use cuda, set \
                        to a specific GPU ID. Default set to use CPU.")
    parser.add_argument('--gpu_number', default=0, help="GPU number to use")
    parser.add_argument('--num_classes', type=int, default=10, help="number \
                            of classes")
    parser.add_argument('--optimizer', type=str, default='sgd', help="type \
                        of optimizer")

    # Data distribution setting
    parser.add_argument('--iid', type=int, default=1,
                        help='Default set to IID. Set to 0 for non-IID.')

    # Detailed settings
    parser.add_argument('--unequal', type=int, default=0,
                        help='whether to use unequal data splits for  \
                        non-i.i.d setting (use 0 for equal splits)')
    parser.add_argument('--stopping_rounds', type=int, default=10,
                        help='rounds of early stopping')
    parser.add_argument('--verbose', type=int, default=1, help='verbose')
    parser.add_argument('--model', type=str, default='cnn', help='model name')
    parser.add_argument('--detail_model', type=str, default='vgg', help='model name')
    parser.add_argument('--kernel_num', type=int, default=9,
                        help='number of each kind of kernel')
    parser.add_argument('--kernel_sizes', type=str, default='3,4,5',
                        help='comma-separated kernel size to \
                            use for convolution')
    parser.add_argument('--num_channels', type=int, default=1, help="number \
                            of channels of imgs")
    parser.add_argument('--norm', type=str, default='batch_norm',
                        help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32,
                        help="number of filters for conv nets -- 32 for \
                            mini-imagenet, 64 for omiglot.")
    parser.add_argument('--max_pool', type=str, default='True',
                        help="Whether use max pooling rather than \
                            strided convolutions")
    parser.add_argument('--attack_ratio', type=float, default=0.0,
                        help='attack ratio')
    parser.add_argument('--data_poison', type=str2bool, default=False,
                        help='True: data poisoning attack, False: no attack')
    parser.add_argument('--model_poison', type=str2bool, default=False,
                        help='True: model poisoning attack, False: no attack')
    parser.add_argument('--model_poison_scale', type=float, default=1,
                        help='scale of model poisoning attack (0.1 to 10)')

    args = parser.parse_args()
    return args


def str2bool(v):
    if v.lower() in ('true'):
        return True
    elif v.lower() in ('false'):
        return False