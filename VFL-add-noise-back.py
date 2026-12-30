import argparse
import logging
import os

import math
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import average_precision_score
from torch import optim

from configs import load_yaml, merge_arg
from models.VFL_models import SubModel, Classifier
from utils import setup_seed, get_dataloader
import pandas as pd
import torch.nn as nn

def save_lists_to_excel(list1, list2, filename):
    # 创建一个字典，其中键是列名，值是列表中的数据
    data = {'List1': list1, 'List2': list2}

    # 使用 Pandas 创建一个数据帧(dataframe)
    df = pd.DataFrame(data)

    # 将数据帧写入 Excel 文件
    df.to_excel(filename, index=False)

# 自定义的梯度函数，用于在反向传播时加入噪声
class NoisyGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input,noise,alpha,device):
        ctx.save_for_backward(input)
        ctx.noise_type=noise
        ctx.alpha=alpha
        ctx.device=device
        return input

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.noise_type=='gaussian':
            noise = torch.randn_like(grad_output) * ctx.alpha  # 加入高斯噪声
        elif ctx.noise_type=='laplace':
            laplace = torch.distributions.Laplace(0, ctx.alpha)
            noise = laplace.sample(grad_output.shape)
        else:
            raise ValueError("Unsupported noise type: choose 'gaussian' or 'laplace'")
        grad_output = grad_output + noise.to(ctx.device)
        return grad_output ,None,None,None


# 包装层，使其在反向传播时使用自定义的梯度函数
class NoisyLayer(nn.Module):
    def __init__(self,noise,alpha,device):
        super(NoisyLayer, self).__init__()
        self.noise=noise
        self.alpha=alpha
        self.device=device

    def forward(self, input):
        return NoisyGradient.apply(input,self.noise,self.alpha,self.device)

class Classifier_back(nn.Module):
    def __init__(self,feature_dim, num_labels,noise,alpha,device,drop=0.5):
        super().__init__()
        self.num_labels = num_labels
        self.noise=noise
        self.alpha=alpha
        self.device=device
        self.model = nn.Sequential(
            NoisyLayer(self.noise,self.alpha,self.device),
            nn.Linear(feature_dim, 40),
            nn.Dropout(drop),
            nn.Linear(40, self.num_labels)
        )

    def forward(self,input_data):
        return self.model(input_data)

def parse_args():
    parser=argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--config',type=str,default='configs/VFL-add-noise-back.yaml',help='path to the config file')
    parser.add_argument('--output_dir',type=str,help='path to the output directory')
    parser.add_argument('--batch_size',type=int,help='batch size')
    parser.add_argument('--epochs',type=int,help='number of epochs')
    parser.add_argument('--lr',type=float,help='learning rate')
    parser.add_argument('--seed',type=int,help='random seed')
    parser.add_argument('--dataset',choices=['mnist','cifar100','cifar10'],type=str,help='dataset')
    parser.add_argument('--log_small_epochs',type=int,help='log small epochs')
    parser.add_argument('--log_iters',type=int,help='log iters')
    parser.add_argument('--noise',type=str)
    parser.add_argument('--alpha',type=str)
    args=parser.parse_args()
    return args

def compute_mAP(y_true, y_pred, n_classes):
    average_precisions = []

    for class_idx in range(n_classes):
        y_true_class = (y_true == class_idx).astype(int)
        y_pred_class = (y_pred == class_idx).astype(int)

        average_precision = average_precision_score(y_true_class, y_pred_class)
        average_precisions.append(average_precision)

    mAP = sum(average_precisions) / n_classes
    return mAP

def main():
    device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    args=parse_args()
    config=load_yaml(args.config)
    args=merge_arg(args,config)
    output_dir=args.output_dir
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
    sub_model_1=SubModel(num_channels).to(device)
    sub_model_2=SubModel(num_channels).to(device)
    classifier=Classifier_back(2*2048,num_labels,args.noise,args.alpha,device).to(device)
    optimizer1 = optim.Adam([{"params": sub_model_1.parameters()}, {"params": classifier.parameters()}],
                            lr=args.lr)
    optimizer2 = optim.Adam(sub_model_2.parameters(), lr=args.lr)
    start_epoch=1
    accs=[]
    mAPs=[]
    global_iter=0
    global_loss=[]
    global_acc=[]
    sub_global_loss=[]
    sub_global_acc=[]
    flag=True
    log_iters=args.log_iters
    sub_log_iter=log_iters//100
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
            feature=torch.cat((sub_feature_1,sub_feature_2),dim=1)
            classes=classifier(feature)
            loss=torch.nn.functional.cross_entropy(classes,label).div(math.log(2))
            acc=(classes.argmax(dim=1)==label).float().mean()
            all_loss+=loss.item()
            all_acc+=acc.item()
            if flag:
                sub_global_acc.append(acc.item())
                sub_global_loss.append(loss.item())
                global_iter+=1
                if global_iter%sub_log_iter==0:
                    global_loss.append(sum(sub_global_loss)/len(sub_global_loss))
                    global_acc.append(sum(sub_global_acc)/len(sub_global_acc))
                    sub_global_loss=[]
                    sub_global_acc=[]
            if global_iter==log_iters:
                flag=False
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
        pred_label=[]
        true_label=[]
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
            feature=torch.cat((sub_feature_1,sub_feature_2),dim=1)
            classes=classifier(feature)
            loss=torch.nn.functional.cross_entropy(classes,label,reduction='sum').div(math.log(2))
            acc=(classes.argmax(dim=1)==label).float().sum()
            all_loss+=loss.item()
            all_acc+=acc.item()
            data_num+=data.shape[0]
            pred_label.append(classes.argmax(dim=1).cpu().numpy())
            true_label.append(label.cpu().numpy())
        mAPs.append(compute_mAP(np.concatenate(true_label),np.concatenate(pred_label),num_labels))
        accs.append(all_acc/data_num)
        logging.info('Epoch: {}-test, Loss: {:.4f}, Acc: {:.4f},mPA:{:.4f}'.format(epoch,all_loss/data_num,all_acc/data_num,mAPs[-1]))
    logging.info('Best Acc on test dataset {:.4f}, mAP is {:.4f}'.format(max(accs),mAPs[np.argmax(accs)]))
    excel_path = os.path.join(log_dir, 'result.xlsx')
    save_lists_to_excel(global_loss, global_acc, excel_path)
    x=np.arange(100)
    plt.figure(1)
    plt.subplot(2,1,1)
    plt.plot(x,global_loss)
    plt.xlabel('iteration')
    plt.ylabel('loss')
    plt.savefig(os.path.join(log_dir,'loss.png'))
    plt.subplot(2,1,2)
    plt.plot(x,global_acc)
    plt.xlabel('iteration')
    plt.ylabel('acc')
    plt.savefig(os.path.join(log_dir,'acc.png'))
    plt.show()



if __name__ == '__main__':
    main()