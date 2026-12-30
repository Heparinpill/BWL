import argparse
import logging
import os

import math
import torch

from configs import load_yaml, merge_arg
from models.mine import MINE
from utils import setup_seed, get_dataloader_for_MI


def parse_args():
    parser= argparse.ArgumentParser(description = 'Run the experiments of MINE')
    parser.add_argument('--config',type=str,default='configs/train_MINE.yaml',help='path to the config file')
    parser.add_argument('--output_dir', default='./result/MINE',
                        help='folder to output the resulting images')
    parser.add_argument('--epochs', type=int, default=30,
                        help='number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='mini-batch size for the SGD')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='initial learning rate')
    parser.add_argument('--n_verbose', type=int, default=-1,
                        help='number of iterations for showing the current MI, if -1, then never')
    parser.add_argument('--n_window', type=int, default=100,
                        help='number of iterations taken into consideration for the averaging the MI (moving average)')
    parser.add_argument('--save_progress', type=int, default=-1,
                        help='sampling rate of the MI, if -1, nothing is saved')
    parser.add_argument('--d', type=int, default=1,
                        help='dimensionality of the Gaussians in the example')
    parser.add_argument('--n_rhos', type=int, default=19,
                        help='number of rhos for the Gaussian experiment')
    parser.add_argument('--dataset', choices=['cifar10', 'mnist','cifar100'], default='mnist',
                        help='example to run')
    parser.add_argument('--seed', type=int, default=1)
    args=parser.parse_args()
    return args

def main():
    args=parse_args()
    config=load_yaml(args.config)
    args=merge_arg(args,config)
    device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    output_dir=args.output_dir
    log_dir=os.path.join(output_dir,'logs')
    os.makedirs(log_dir,exist_ok=True)
    args_save_path=os.path.join(log_dir,'args.log')
    logging.basicConfig(filename=os.path.join(log_dir, 'train_VIB.log'), level=logging.INFO,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', datefmt='%m/%d/%Y %H:%M:%S')
    args_dict = vars(args)
    with open(args_save_path, 'w') as f:
        for k, v in args_dict.items():
            f.write(f'{k}: {v}\n')
    setup_seed(args.seed)
    dataloader=get_dataloader_for_MI(args.dataset,args.batch_size)
    if args.dataset == 'mnist':
        num_channels = 1
        num_labels = 10
    elif args.dataset == 'cifar100':
        num_channels = 3
        num_labels = 100
    elif args.dataset == 'cifar10':
        num_channels = 3
        num_labels = 10
    mine_network=MINE(network_type='cnn').to(device)
    optimizer=torch.optim.Adam(mine_network.parameters(),lr=args.learning_rate)
    moving_average_expT=1
    mi=torch.empty(args.n_window)
    moving_average_rate=0.01
    if args.save_progress > 0:
        mi_progress = torch.empty(args.n_iterations // args.save_progress)
    global_iteration=1
    writer= {'loss': 0,'epoch':0}
    for epoch in range(1,args.epochs+1):
        for X,Y,Y_tilde in dataloader:
            X = torch.autograd.Variable(X).to(device)
            Y = torch.autograd.Variable(Y).to(device)
            Y_tilde = torch.autograd.Variable(Y_tilde).to(device)

            T = mine_network(X, Y).mean()
            expT = torch.exp(mine_network(X, Y_tilde)).mean()
            #mi_lb = (T - torch.log(expT)).item() / math.log(2)
            mi_lb=(T - torch.log(expT)).item()
            moving_average_expT = ((1 - moving_average_rate) * moving_average_expT + moving_average_rate * expT).item()
            loss = -1.0 * (T - expT / moving_average_expT)
            writer['loss'] += loss.item()
            writer['epoch'] += 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                mi[global_iteration % args.n_window] = mi_lb
                if global_iteration >= args.n_window and global_iteration % args.n_verbose == args.n_verbose - 1:
                    print(f'Iteration {global_iteration + 1}: {mi.mean().item()} loss : {writer["loss"] / writer["epoch"]}')
                    writer['loss'] = 0
                    writer['epoch'] = 0

                if args.save_progress > 0 and global_iteration % args.save_progress == args.save_progress - 1:
                    mi_progress[int(global_iteration / args.save_progress)] = mi.mean().item()

            global_iteration += 1

if __name__ == '__main__':
    main()