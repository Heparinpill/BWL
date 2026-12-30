import argparse
import logging
import os

import math
import numpy as np
import torch
from matplotlib import pyplot as plt

import utils
from configs import load_yaml, merge_arg
from models.mine import MINE
from utils import setup_seed


def parse_args():
    parser=argparse.ArgumentParser(description='train_MINE')
    parser.add_argument('--config',type=str,default='configs/train_MINE.yaml',help='path to the config file')
    parser.add_argument('--output_dir',type=str,help='path to the output directory')
    parser.add_argument('--batch_size',type=int,help='batch size')
    parser.add_argument('--epochs',type=int,help='number of epochs')
    parser.add_argument('--lr',type=float,help='learning rate')
    parser.add_argument('--seed',type=int,help='random seed')
    parser.add_argument('--data_dim',type=int,help='data dimension')
    parser.add_argument('--input_size',type=int,help='input size')
    args=parser.parse_args()
    return args

def train(dataset,mine,device,lr,batch_size,epochs,n_window=100):
    optimizer=torch.optim.Adam(mine.parameters(),lr=lr)
    moving_average_rate=0.01
    moving_average_expT=1
    mi=torch.empty(n_window)
    for epoch in range(epochs):
        X,Y,Y_tilde=dataset.sample_batch(batch_size)
        X = torch.autograd.Variable(X).to(device)
        Y = torch.autograd.Variable(Y).to(device)
        Y_tilde = torch.autograd.Variable(Y_tilde).to(device)
        T=mine(X,Y).mean()
        expT=torch.exp(mine(X, Y_tilde)).mean()
        mi_lb=(T - torch.log(expT)).item() / math.log(2)
        moving_average_expT =((1-moving_average_rate) * moving_average_expT + moving_average_rate * expT).item()
        loss = -1.0 * (T - expT / moving_average_expT)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            mi[epoch % n_window] = mi_lb
            if epoch >= n_window and epoch % 100 == 100 - 1:
                print(f'Iteration {epoch + 1}: {mi.mean().item()}')

    return mi.mean().item()



def main():
    device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    args=parse_args()
    config=load_yaml(args.config)
    args=merge_arg(args,config)
    output_dir=args.output_dir
    log_dir=os.path.join(output_dir,'logs')
    os.makedirs(log_dir,exist_ok=True)
    args_save_path=os.path.join(log_dir,'args.log')
    logging.basicConfig(filename=os.path.join(log_dir, 'train_MINE.log'), level=logging.INFO,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', datefmt='%m/%d/%Y %H:%M:%S')
    args_dict = vars(args)
    with open(args_save_path, 'w') as f:
        for k, v in args_dict.items():
            f.write(f'{k}: {v}\n')
    setup_seed(args.seed)
    n_rhos=19
    d=args.data_dim
    MI_real=np.empty(n_rhos)
    MI_mine=np.empty(n_rhos)
    rhos=np.linspace(-0.95,0.95,n_rhos)
    for i,rho in enumerate(rhos):
        print(f'Computing MI for rho {rho:.2f}')
        cov = np.eye(2 * d)
        cov[d:2 * d, 0:d] = rho * np.eye(d)
        cov[0:d, d:2 * d] = rho * np.eye(d)
        MI_real[i] = - 0.5 * np.log(np.linalg.det(cov)) / np.log(2)
        dataset=utils.BiVariateGaussianDatasetForMI(d,rho,5000)
        mine=MINE(2*d).to(device)
        MI_mine[i]=train(dataset,mine,device,args.lr,args.batch_size,args.epochs)
        print(f'Rho {rho:.2f}: Real ({MI_real[i]:.3f}) - Estimated ({MI_mine[i]:.3f})')

    #plt.plot(rhos, MI_real, 'black', label='Real MI')
    plt.plot(rhos, MI_mine, 'orange', label='Estimated MI')
    plt.legend()
    plt.savefig(f'./result/mine/figures/{d}-dimensional_gaussian_mi.png')




if __name__ == '__main__':
    main()