import argparse
import logging
import os

import torch
from torch import optim

from configs import load_yaml, merge_arg
from models.CAFE import local_embedding, server
from models.VFL_models import SubModel, Classifier
from utils import setup_seed, optimizer_for_cafe, dummy_middle_output_gradient_init, Optimizer_for_middle_input, \
    dummy_middle_input_init, get_dataloader_for_CAFE, dummy_data_init, select_index, take_gradient


def parse_args():
    parser= argparse.ArgumentParser(description='VFL+CAFE')
    parser.add_argument('--config',type=str,default='configs/VFL+CAFE.yaml',help='path to the config file')
    parser.add_argument('--output_dir',type=str,help='path to the output directory')
    parser.add_argument('--batch_size',type=int,help='batch size')
    parser.add_argument('--data_total_num',type=int,help='total number of data')
    parser.add_argument('--max_iters',type=int,help='max iters')
    parser.add_argument('--lr',type=float,help='learning rate')
    parser.add_argument('--lr_cafe',type=float,help='learning rate of cafe')
    parser.add_argument('--seed',type=int,help='random seed')
    parser.add_argument('--learning_rate_first_shot',type=float,help='learning rate of first shots')
    parser.add_argument('--dataset',choices=['mnist','cifar100','cifar10'],type=str,help='dataset')
    parser.add_argument('--log_small_epochs',type=int,help='log small epochs')
    args=parser.parse_args()
    return args

def main():
    args = parse_args()
    config = load_yaml(args.config)
    args = merge_arg(args, config)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    output_dir = args.output_dir
    log_dir = os.path.join(output_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    args_save_path = os.path.join(log_dir, 'args.log')
    logging.basicConfig(filename=os.path.join(log_dir, 'VFL+CAFE.log'), level=logging.INFO,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', datefmt='%m/%d/%Y %H:%M:%S')
    args_dict = vars(args)
    with open(args_save_path, 'w') as f:
        for k, v in args_dict.items():
            f.write(f'{k}: {v}\n')
    setup_seed(args.seed)
    if args.dataset == 'mnist':
        num_channels = 1
        num_labels = 10
    elif args.dataset == 'cifar100':
        num_channels = 3
        num_labels = 100
    elif args.dataset == 'cifar10':
        num_channels = 3
        num_labels = 10
    else:
        raise NotImplementedError
    number_of_workers=2
    local_net=[]
    for worker_index in range(number_of_workers):
        temp_net=local_embedding(num_channels,num_labels).to(device)
        local_net.append(temp_net)
    Server=server(num_labels).to(device)
    optimizer_server=torch.optim.Adam(Server.parameters(),lr=args.lr)
    optimizers=[]
    for worker_index in range(number_of_workers):
        optimizers.append(torch.optim.Adam(local_net[worker_index].parameters(),lr=args.lr))
    optimizer_cafe=optimizer_for_cafe(number_of_workers,args.data_total_num,args.lr_cafe)
    optimizer1=torch.optim.SGD(lr=args.learning_rate_first_shot)
    dummy_middle_output_gradient = dummy_middle_output_gradient_init(number_of_workers, args.data_total_num, feature_space=256,seed=args.seed)
    optimizer2=Optimizer_for_middle_input(number_of_workers,args.data_total_num,args.learning_rate_double_shot,2048)
    dummy_middle_input =dummy_middle_input_init(number_of_workers, args.data_total_num, feature_space=2048,seed=args.seed)
    real_dataloader,test_dataloader=get_dataloader_for_CAFE(args.dataset,args.data_total_num,args.batch_size)
    dummy_data, dummy_labels = dummy_data_init(number_of_workers, args.data_total_num,args.seed, pretrain=False, true_label=None)

    for iter in range(args.max_iters):

        random_lists=select_index(iter,args.data_total_num,args,args.seed)
        true_gradient, batch_real_data, real_middle_input, middle_output_gradient, train_loss, train_acc \
            = take_gradient(number_of_workers, random_lists, real_dataloader, local_net, Server)




if __name__ == '__main__':
    main()