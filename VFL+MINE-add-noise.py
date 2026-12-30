import argparse
import copy
import logging
import os
from random import random, randint,sample

import math
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import average_precision_score
from torch import optim

from configs import load_yaml, merge_arg
from models.VFL_models import SubModel, Classifier, ClassifierForLia, SubModelForLia
from models.mine import MINE_for_VFL
from utils import setup_seed, get_dataloader

def save_lists_to_excel(list1, filename):
    # 创建一个字典，其中键是列名，值是列表中的数据
    data = {'mi': list1}

    # 使用 Pandas 创建一个数据帧(dataframe)
    df = pd.DataFrame(data)

    # 将数据帧写入 Excel 文件
    df.to_excel(filename, index=False)

def add_gaussian_noise(tensor, alpha,device,noise):
    if noise=='gaussian':
        noise = torch.randn(tensor.size()) * alpha
    elif noise=='laplace':
        noise=torch.distributions.laplace.Laplace(0,alpha).sample(tensor.size())
    noise=noise.to(tensor.device)
    tensor=tensor.to(device)
    noisy_tensor = tensor + noise
    return noisy_tensor.to(device)

def parse_args():
    parser=argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--config',type=str,default='configs/VFL+MINE-add-noise.yaml',help='path to the config file')
    parser.add_argument('--output_dir',type=str,help='path to the output directory')
    parser.add_argument('--batch_size',type=int,help='batch size')
    parser.add_argument('--epochs',type=int,help='number of epochs')
    parser.add_argument('--lr',type=float,help='learning rate')
    parser.add_argument('--seed',type=int,help='random seed')
    parser.add_argument('--dataset',choices=['mnist','cifar100','cifar10'],type=str,help='dataset')
    parser.add_argument('--log_small_epochs',type=int,help='log small epochs')
    parser.add_argument('--log_iters',type=int,help='log iters')
    parser.add_argument('--lr_MINE',type=float,help='learning rate of MINE')
    parser.add_argument('--gaussian_noise',type=float,help='gaussian noise')
    parser.add_argument('--noise',type=str,help='noise type')
    args=parser.parse_args()
    return args

def main():
    device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    args=parse_args()
    config=load_yaml(args.config)
    args=merge_arg(args,config)
    output_dir=args.output_dir
    output_dir=os.path.join(output_dir,str(args.gaussian_noise),str(args.seed))
    log_dir=os.path.join(output_dir,'logs')
    os.makedirs(log_dir,exist_ok=True)
    args_save_path=os.path.join(log_dir,'args.log')
    logging.basicConfig(filename=os.path.join(log_dir, 'VFL.log'), level=logging.INFO,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', datefmt='%m/%d/%Y %H:%M:%S')
    args_dict = vars(args)
    with open(args_save_path, 'w') as f:
        for k, v in args_dict.items():
            f.write(f'{k}: {v}\n')
    setup_seed(args.seed)
    train_data,test_data=get_dataloader(args.dataset,args.batch_size)
    if args.dataset == 'mnist':
        num_channels = 1
        num_labels = 10
    elif args.dataset == 'cifar100':
        num_channels = 3
        num_labels = 100
    elif args.dataset == 'cifar10':
        num_channels = 3
        num_labels = 10
    elif args.dataset == 'fmnist':
        num_channels = 1
        num_labels = 10
    else:
        raise NotImplementedError
    sub_model_1 = SubModelForLia(num_channels, num_labels).to(device)
    sub_model_2 = SubModelForLia(num_channels, num_labels).to(device)
    best_sub_model_2=SubModelForLia(num_channels, num_labels).to(device)
    classifier = ClassifierForLia(2 * num_labels, num_labels).to(device)
    optimizer1 = optim.Adam([{"params": sub_model_1.parameters()}, {"params": classifier.parameters()}],
                            lr=args.lr)
    optimizer2 = optim.Adam(sub_model_2.parameters(), lr=args.lr)
    start_epoch=1
    best_acc=0
    for epoch in range(start_epoch,args.epochs+1):
        small_epoch = 1
        all_loss=0
        all_acc=0
        for data,label in train_data:
            sub_model_1.train()
            sub_model_2.train()
            classifier.train()
            data=data.to(device)
            label=label.to(device)
            optimizer1.zero_grad()
            optimizer2.zero_grad()
            sub_data_1=data[:,:,0:16,:]
            sub_data_2=data[:,:,16:32,:]
            sub_feature_1=sub_model_1(sub_data_1).view(label.shape[0],-1)
            sub_feature_2=sub_model_2(sub_data_2).view(label.shape[0],-1)
            sub_feature_2=add_gaussian_noise(sub_feature_2,args.gaussian_noise,device,args.noise).to(device)
            feature=torch.cat((sub_feature_1,sub_feature_2),dim=1)
            classes=classifier(feature)
            loss=torch.nn.functional.cross_entropy(classes,label).div(math.log(2))
            acc=(classes.argmax(dim=1)==label).float().mean()
            all_loss+=loss.item()
            all_acc+=acc.item()
            if small_epoch%args.log_small_epochs==0:
                logging.info('Epoch: {}-train, Processing: {}/{}, Loss: {:.4f}, Acc: {:.4f}'.format(epoch,small_epoch*args.batch_size,len(train_data)*args.batch_size,all_loss/args.log_small_epochs,all_acc/args.log_small_epochs))
                all_loss=0
                all_acc=0
            loss.backward()
            optimizer1.step()
            optimizer2.step()
            small_epoch+=1

        all_loss = 0
        all_acc = 0
        data_num=0
        for data,label in test_data:
            sub_model_1.eval()
            sub_model_2.eval()
            classifier.eval()
            data=data.to(device)
            label=label.to(device)
            sub_data_1=data[:,:,0:16,:]
            sub_data_2=data[:,:,16:32,:]
            sub_feature_1=sub_model_1(sub_data_1).view(label.shape[0],-1)
            sub_feature_2=sub_model_2(sub_data_2).view(label.shape[0],-1)
            sub_feature_2=add_gaussian_noise(sub_feature_2,args.gaussian_noise,device,args.noise).to(device)
            feature=torch.cat((sub_feature_1,sub_feature_2),dim=1)
            classes=classifier(feature)
            loss=torch.nn.functional.cross_entropy(classes,label,reduction='sum').div(math.log(2))
            acc=(classes.argmax(dim=1)==label).float().sum()
            all_loss+=loss.item()
            all_acc+=acc.item()
            data_num+=data.shape[0]
            if acc>best_acc:
                best_acc=acc
                best_sub_model_2=copy.deepcopy(sub_model_2)
        logging.info('Epoch: {}-test, Loss: {:.4f}, Acc: {:.4f}'.format(epoch,all_loss/data_num,all_acc/data_num))

    mine=MINE_for_VFL(num_channels,10).to(device)
    optimizer_MINE=torch.optim.Adam(mine.parameters(),lr=args.lr_MINE)
    mi=[]
    best_sub_model_2.eval()
    for param in best_sub_model_2.parameters():
        param.requires_grad = False
    for big_epoch in range(10):
        for epoch, (data, _) in enumerate(train_data):
            data = data.to(device)
            random_index = sample(range(len(train_data.dataset)), data.shape[0])
            data_new = [train_data.dataset[i] for i in random_index]
            data_new = torch.stack([data for data, _ in data_new]).to(device)
            sub_data_2 = data[:, :, 16:32, :]
            sub_data_new_2 = data_new[:, :, 16:32, :]
            sub_feature_2 = best_sub_model_2(sub_data_2).view(data.shape[0], -1)
            sub_feature_new_2 = best_sub_model_2(sub_data_new_2).view(data_new.shape[0], -1)
            sub_feature_2 = add_gaussian_noise(sub_feature_2, args.gaussian_noise, device,args.noise).to(device)
            sub_feature_new_2 = add_gaussian_noise(sub_feature_new_2, args.gaussian_noise, device,args.noise).to(device)
            X = sub_data_2.clone().detach()
            Y = sub_feature_2.clone().detach()
            Y_tilde = sub_feature_new_2.clone().detach()
            optimizer_MINE.zero_grad()
            '''T=mine(X,Y).mean()
            expT=torch.exp(mine(X, Y_tilde)).mean()
            mi_lb=(T - torch.log(expT)).item() / math.log(2)
            moving_average_expT = ((1 - moving_average_rate) * moving_average_expT + moving_average_rate * expT).item()
            loss = -1.0 * (T - expT / moving_average_expT)'''
            pred_xy = mine(X, Y)
            pred_x_y = mine(X, Y_tilde)
            loss = - np.log2(np.exp(1)) * (torch.mean(pred_xy) - torch.log(torch.mean(torch.exp(pred_x_y))))
            mi_lb = -loss.item()
            loss.backward()
            optimizer_MINE.step()
            mi.append(mi_lb)
    save_lists_to_excel(mi, os.path.join(log_dir, 'mi.xlsx'))








if __name__ == '__main__':
    main()