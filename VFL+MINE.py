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
from Code.models.model_sets import ResNet,ResNet18
from models.mine import MINE_for_VFL
from utils import setup_seed, get_dataloader

def save_lists_to_excel(list1, filename):
    # 创建一个字典，其中键是列名，值是列表中的数据
    data = {'mi': list1}

    # 使用 Pandas 创建一个数据帧(dataframe)
    df = pd.DataFrame(data)

    # 将数据帧写入 Excel 文件
    df.to_excel(filename, index=False)

def parse_args():
    parser=argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--config',type=str,default='configs/VFL+MINE.yaml',help='path to the config file')
    parser.add_argument('--output_dir',type=str,help='path to the output directory')
    parser.add_argument('--batch_size',type=int,help='batch size')
    parser.add_argument('--epochs',type=int,help='number of epochs')
    parser.add_argument('--lr',type=float,help='learning rate')
    parser.add_argument('--seed',type=int,help='random seed')
    parser.add_argument('--dataset',type=str,help='dataset')
    parser.add_argument('--log_small_epochs',type=int,help='log small epochs')
    parser.add_argument('--log_iters',type=int,help='log iters')
    parser.add_argument('--lr_MINE',type=float,help='learning rate of MINE')
    args=parser.parse_args()
    return args

def main():
    device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    args=parse_args()
    config=load_yaml(args.config)
    args=merge_arg(args,config)
    output_dir=args.output_dir
    output_dir=os.path.join(output_dir,str(args.seed))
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
    sub_model_1 = ResNet18(num_labels,num_channels).to(device)
    sub_model_2 = ResNet18(num_labels,num_channels).to(device)
    sub_model_3 = ResNet18(num_labels, num_channels).to(device)
    classifier1 = ClassifierForLia(2 * num_labels, num_labels).to(device)
    classifier2 = ClassifierForLia(3 * num_labels, num_labels).to(device)
    best_sub_model_2=ResNet18(num_labels,num_channels).to(device)

    optimizer1 = optim.Adam([{"params": sub_model_1.parameters()}, {"params": classifier1.parameters()}],
                            lr=args.lr)
    optimizer2 = optim.Adam(sub_model_2.parameters(), lr=args.lr)
    optimizer3 = optim.Adam([{"params": sub_model_3.parameters()}, {"params": classifier2.parameters()}],
                            lr=args.lr)
    start_epoch=1
    best_acc=0
    for epoch in range(start_epoch,args.epochs+1):
        small_epoch = 1
        all_loss1=0
        all_acc1=0
        all_loss2 = 0
        all_acc2 = 0

        for data,label in train_data:
            sub_model_1.train()
            sub_model_2.train()
            sub_model_3.train()
            classifier1.train()
            classifier2.train()
            data=data.to(device)
            label=label.to(device)
            optimizer1.zero_grad()
            optimizer2.zero_grad()
            sub_data_1 = data[:, :, 13:16, :]
            sub_data_2 = data[:, :, 16:32, :]
            sub_data_3 = data[:, :, 0:16, :]
            sub_feature_1 = sub_model_1(sub_data_1).view(label.shape[0], -1)
            sub_feature_2 = sub_model_2(sub_data_2).view(label.shape[0], -1)

            feature1 = torch.cat((sub_feature_1, sub_feature_2), dim=1)
            classes1 = classifier1(feature1)
            loss1 = torch.nn.functional.cross_entropy(classes1, label).div(math.log(2))

            total_loss = loss1
            acc1 = (classes1.argmax(dim=1) == label).float().mean()
            all_loss1 += total_loss.item()
            all_acc1 += acc1.item()


            if small_epoch%args.log_small_epochs==0:
                logging.info('Epoch: {}-train, Processing: {}/{}, Loss: {:.4f}, Acc: {:.4f}'.format(epoch,small_epoch*args.batch_size,len(train_data)*args.batch_size,all_loss1/args.log_small_epochs,all_acc1/args.log_small_epochs))
                all_loss1=0
                all_acc1=0
            total_loss.backward(retain_graph=True)
            optimizer1.step()
            optimizer2.step()
            optimizer3.zero_grad()
            sub_feature_3 = sub_model_3(sub_data_3).view(label.shape[0], -1)
            feature2 = torch.cat((sub_feature_3, feature1.detach()), dim=1)
            classes2 = classifier2(feature2)
            loss2 = torch.nn.functional.cross_entropy(classes2, label).div(math.log(2))
            acc2 = (classes2.argmax(dim=1) == label).float().mean()
            all_loss2 += loss2.item()
            all_acc2 += acc2.item()
            if small_epoch % args.log_small_epochs == 0:
                logging.info('Epoch: {}-train_VFL2, Processing: {}/{}, Loss: {:.4f}, Acc: {:.4f}'.format(epoch,
                                                                                                         small_epoch * args.batch_size,
                                                                                                         len(train_data) * args.batch_size,
                                                                                                         all_loss2 / args.log_small_epochs,
                                                                                                         all_acc2 / args.log_small_epochs))
                all_loss2 = 0
                all_acc2 = 0
            loss2.backward()
            optimizer3.step()
            small_epoch += 1

        all_loss = 0
        all_acc = 0
        data_num=0
        for data,label in test_data:
            sub_model_1.eval()
            sub_model_2.eval()
            sub_model_3.eval()
            classifier2.eval()
            data=data.to(device)
            label=label.to(device)
            sub_data_1 = data[:, :, 13:16, :]
            sub_data_2 = data[:, :, 16:32, :]
            sub_data_3 = data[:, :, 0:16, :]
            sub_feature_1 = sub_model_1(sub_data_1).view(label.shape[0], -1)
            sub_feature_2 = sub_model_2(sub_data_2).view(label.shape[0], -1)
            sub_feature_3 = sub_model_3(sub_data_3).view(label.shape[0], -1)
            feature = torch.cat((sub_feature_3, sub_feature_1, sub_feature_2), dim=1)
            classes = classifier2(feature)
            loss = torch.nn.functional.cross_entropy(classes, label, reduction='sum').div(math.log(2))
            acc = (classes.argmax(dim=1) == label).float().sum()
            all_loss+=loss.item()
            all_acc+=acc.item()
            data_num+=data.shape[0]
            if acc>best_acc:
                best_acc=acc
                best_sub_model_2=copy.deepcopy(sub_model_1)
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
            sub_data_2 = data[:, :, 13:16, :]
            sub_data_2_origin = data[:, :, 0:16, :]
            sub_data_new_2 = data_new[:, :, 13:16, :]
            sub_feature_2 = best_sub_model_2(sub_data_2).view(data.shape[0], -1)
            sub_feature_new_2 = best_sub_model_2(sub_data_new_2).view(data_new.shape[0], -1)
            X = sub_data_2_origin.clone().detach()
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