import argparse
import copy
import logging
import os
from random import sample

import math
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import average_precision_score
from torch import optim
from torch.autograd import Variable

from configs import load_yaml, merge_arg
from models.VFL_models import SubModel, Classifier, SubModelForLia, ClassifierForLia, SubModelForLia4
from models.VIB import ToyNet, Weight_EMA_Update
from models.mine import MINE_for_VFL, MINE_for_VFL4
from utils import setup_seed, get_dataloader
import pandas as pd

def save_lists_to_excel(list1, list2, filename):
    # 创建一个字典，其中键是列名，值是列表中的数据
    data = {'List1': list1, 'List2': list2}

    # 使用 Pandas 创建一个数据帧(dataframe)
    df = pd.DataFrame(data)

    # 将数据帧写入 Excel 文件
    df.to_excel(filename, index=False)

def reparametrize(mu,std):
    eps=Variable(std.data.new(std.size()).normal_())
    return mu+eps*std

def parser_args():
    parser=argparse.ArgumentParser(description='VFL+VIB')
    parser.add_argument('--config',type=str,default='configs/VFL+MINE+VIB-4.yaml',help='path to the config file')
    parser.add_argument('--output_dir',type=str,help='path to the output directory')
    parser.add_argument('--batch_size',type=int,help='batch size')
    parser.add_argument('--epochs',type=int,help='number of epochs')
    parser.add_argument('--lr_VFL',type=float,help='learning rate')
    parser.add_argument('--lr_VIB',type=float,help='learning rate')
    parser.add_argument('--seed',type=int,help='random seed')
    parser.add_argument('--dataset',type=str,help='dataset')
    parser.add_argument('--log_small_epochs',type=int,help='log small epochs')
    parser.add_argument('--K',type=int,help='dimension of encoding Z')
    parser.add_argument('--beta',type=float,help='beta')
    parser.add_argument('--num_avg',type=int,help='the number of samples when perform multi-shot prediction')
    parser.add_argument('--lr_MINE',type=float,help='learning rate of MINE')
    args=parser.parse_args()
    return args

def save_lists_to_excel(list1, filename):
    # 创建一个字典，其中键是列名，值是列表中的数据
    data = {'mi': list1}

    # 使用 Pandas 创建一个数据帧(dataframe)
    df = pd.DataFrame(data)

    # 将数据帧写入 Excel 文件
    df.to_excel(filename, index=False)

def main():
    args=parser_args()
    config=load_yaml(args.config)
    args=merge_arg(args,config)
    device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    output_dir=args.output_dir
    log_dir=os.path.join(output_dir,'logs')
    os.makedirs(log_dir,exist_ok=True)
    args_save_path=os.path.join(log_dir,'args.log')
    logging.basicConfig(filename=os.path.join(log_dir, 'VFL+VIB.log'), level=logging.INFO,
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
    sub_model_1 = SubModelForLia4(num_channels, num_labels).to(device)
    sub_model_2 = SubModelForLia4(num_channels, num_labels).to(device)
    sub_model_3 = SubModelForLia4(num_channels, num_labels).to(device)
    sub_model_4 = SubModelForLia4(num_channels, num_labels).to(device)
    best_sub_model_2 = SubModelForLia4(num_channels, num_labels).to(device)
    classifier = ClassifierForLia(4 * num_labels, num_labels).to(device)
    optimizer1 = optim.Adam([{"params": sub_model_1.parameters()}, {"params": classifier.parameters()}],
                            lr=args.lr_VFL)
    optimizer2 = optim.Adam([{"params": sub_model_2.parameters()}, {"params": sub_model_3.parameters()}, {"params": sub_model_4.parameters()}],
                            lr=args.lr_VFL)
    VIB=ToyNet(num_labels,num_labels).to(device)
    best_VIB=ToyNet(num_labels,num_labels).to(device)
    optimizer_VIB=optim.Adam(VIB.parameters(),lr=args.lr_VIB,betas=(0.5,0.999))
    VIB.weight_init()
    toy_net_ema=Weight_EMA_Update(VIB,VIB.state_dict(),decay=0.999)
    scheduler=optim.lr_scheduler.ExponentialLR(optimizer_VIB,gamma=0.97)
    start_epoch=1
    best_acc=0
    for epoch in range(start_epoch,args.epochs+1):
        all_acc=0
        all_label_loss=0
        all_info_loss=0
        all_total_loss=0
        print('Epoch:{}'.format(epoch))
        for small_epoch,(data,label) in enumerate(train_data):
            sub_model_1.train()
            sub_model_2.train()
            sub_model_3.train()
            sub_model_4.train()
            classifier.train()
            VIB.train()
            toy_net_ema.model.train()
            data=data.to(device)
            label=label.to(device)
            optimizer1.zero_grad()
            optimizer2.zero_grad()
            optimizer_VIB.zero_grad()
            sub_data_1=data[:,:,0:16,0:16]
            sub_data_2=data[:,:,0:16,16:32]
            sub_data_3=data[:,:,16:32,0:16]
            sub_data_4=data[:,:,16:32,16:32]
            sub_feature_1=sub_model_1(sub_data_1)
            sub_feature_2=sub_model_2(sub_data_2).view(label.shape[0],-1)
            sub_feature_3=sub_model_3(sub_data_3)
            sub_feature_4=sub_model_4(sub_data_4)
            (mu_2, std_2),_=VIB(sub_feature_2)
            sub_simple_feature_2=reparametrize(mu_2, std_2)
            simple_feature=torch.cat((sub_feature_1, sub_simple_feature_2,sub_feature_3,sub_feature_4), dim=1)
            classes=classifier(simple_feature)
            label_loss=torch.nn.functional.cross_entropy(classes,label).div(math.log(2))
            acc=(classes.argmax(dim=1)==label).float().mean()
            info_loss_1=-0.5*(1 + 2 * std_2.log() - mu_2.pow(2) - std_2.pow(2)).sum(1).mean().div(math.log(2))
            info_loss=info_loss_1
            total_loss=label_loss+args.beta*info_loss
            all_info_loss+=info_loss.item()
            all_label_loss+=label_loss.item()
            all_total_loss+=total_loss.item()
            all_acc+=acc.item()
            izy_bound = math.log(10, 2) - label_loss
            izx_bound = info_loss
            if small_epoch%args.log_small_epochs==0:
                logging.info('Epoch: {}-train, Processing: {}/{}, Total_Loss: {:.4f}, Acc: {:.4f}, Label_Loss: {:.4f}, Info_Loss: {:.4f}, IZY: {:.2f}, IZX: {:.2f}'.format(epoch,small_epoch*args.batch_size,len(train_data)*args.batch_size,all_total_loss/args.log_small_epochs,all_acc/args.log_small_epochs,all_label_loss/args.log_small_epochs,all_info_loss/args.log_small_epochs,izy_bound,izx_bound))
                all_acc=0
                all_label_loss=0
                all_info_loss=0
                all_total_loss=0
            total_loss.backward()
            optimizer1.step()
            optimizer2.step()
            optimizer_VIB.step()
            toy_net_ema.update(VIB.state_dict())

        if epoch%2==0:
            scheduler.step()

        all_loss = 0
        all_acc = 0
        total_num = 0
        for small_epoch,(data,label) in enumerate(test_data):
            sub_model_1.eval()
            sub_model_2.eval()
            sub_model_3.eval()
            sub_model_4.eval()
            classifier.eval()
            VIB.eval()
            toy_net_ema.model.eval()
            data=data.to(device)
            label=label.to(device)
            sub_data_1=data[:,:,0:16,0:16]
            sub_data_2=data[:,:,0:16,16:32]
            sub_data_3=data[:,:,16:32,0:16]
            sub_data_4=data[:,:,16:32,16:32]
            sub_feature_1=sub_model_1(sub_data_1)
            sub_feature_2=sub_model_2(sub_data_2).view(label.shape[0],-1)
            sub_feature_3=sub_model_3(sub_data_3)
            sub_feature_4=sub_model_4(sub_data_4)
            (mu_2, std_2),_=VIB(sub_feature_2)
            sub_simple_feature_2=reparametrize(mu_2, std_2)
            simple_feature=torch.cat((sub_feature_1, sub_simple_feature_2,sub_feature_3,sub_feature_4), dim=1)
            classes=classifier(simple_feature)
            label_loss=torch.nn.functional.cross_entropy(classes,label,reduction='sum').div(math.log(2))
            acc=(classes.argmax(dim=1)==label).float().sum()
            info_loss_1=-0.5*(1 + 2 * std_2.log() - mu_2.pow(2) - std_2.pow(2)).sum().mean().div(math.log(2))
            info_loss=info_loss_1
            total_loss=label_loss+args.beta*info_loss
            all_info_loss+=info_loss.item()
            all_label_loss+=label_loss.item()
            all_total_loss+=total_loss.item()
            all_acc+=acc.item()
            total_num+=data.shape[0]
            izy_bound += math.log(10, 2) - label_loss.item()
            izx_bound += info_loss.item()
            if acc>best_acc:
                best_acc=acc
                best_sub_model_2=copy.deepcopy(sub_model_2)
                best_VIB=copy.deepcopy(VIB)

        logging.info(
            'Epoch: {}-test, Total_Loss: {:.4f}, Acc: {:.4f}, Label_Loss: {:.4f}, Info_Loss: {:.4f}, IZY: {:.2f}, IZX: {:.2f}'.format(
                epoch, all_total_loss / total_num, all_acc / total_num, all_label_loss / total_num,
                       all_info_loss / total_num, izy_bound / total_num, izx_bound / total_num))

    mine = MINE_for_VFL4(num_channels, 10).to(device)
    optimizer_MINE = torch.optim.Adam(mine.parameters(), lr=args.lr_MINE)
    mi = []
    best_sub_model_2.eval()
    best_VIB.eval()
    for param in best_sub_model_2.parameters():
        param.requires_grad = False
    for big_epoch in range(10):
        for epoch, (data, _) in enumerate(train_data):
            data = data.to(device)
            random_index = sample(range(len(train_data.dataset)), data.shape[0])
            data_new = [train_data.dataset[i] for i in random_index]
            data_new = torch.stack([data for data, _ in data_new]).to(device)
            sub_data_2 = data[:, :, 0:16, 16:32]
            sub_data_new_2 = data_new[:, :, 0:16, 16:32]
            sub_feature_2 = best_sub_model_2(sub_data_2).view(data.shape[0], -1)
            sub_feature_new_2 = best_sub_model_2(sub_data_new_2).view(data_new.shape[0], -1)
            (mu_2, std_2), _ = best_VIB(sub_feature_2)
            sub_simple_feature_2 = reparametrize(mu_2, std_2)
            (mu_new_2, std_new_2), _ = best_VIB(sub_feature_new_2)
            sub_simple_feature_new_2 = reparametrize(mu_new_2, std_new_2)
            X = sub_data_2.clone().detach()
            Y = sub_simple_feature_2.clone().detach()
            Y_tilde = sub_simple_feature_new_2.clone().detach()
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