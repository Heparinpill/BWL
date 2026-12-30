import argparse
import logging
import os

import math
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import average_precision_score
from torch import optim
from torch.autograd import Variable

from configs import load_yaml, merge_arg
from models.VFL_models import SubModel, Classifier
from models.VIB import ToyNet, Weight_EMA_Update
from InfoNet.infer import compute_smi_mean, load_model
from utils import setup_seed, get_dataloader, get_dataloader_missing
import pandas as pd


def add_gaussian_noise(tensor, alpha,device,noise):
    if noise=='gaussian':
        noise = torch.randn(tensor.size()) * alpha
    elif noise=='laplace':
        noise=torch.distributions.laplace.Laplace(0,alpha).sample(tensor.size())
    noise=noise.to(tensor.device)
    tensor=tensor.to(device)
    noisy_tensor = tensor + noise
    return noisy_tensor.to(device)
def save_lists_to_excel(list1, list2, filename):
    # 创建一个字典，其中键是列名，值是列表中的数据
    data = {'acc': list1, 'mAP': list2}

    # 使用 Pandas 创建一个数据帧(dataframe)
    df = pd.DataFrame(data)

    # 将数据帧写入 Excel 文件
    df.to_excel(filename, index=False)

def reparametrize(mu,std):
    eps=Variable(std.data.new(std.size()).normal_())
    return mu+eps*std

def parser_args():
    parser=argparse.ArgumentParser(description='VFL+VIB')
    parser.add_argument('--config',type=str,default='configs/dba_missing+InfoNet+VIB_HFL.yaml',help='path to the config file')
    parser.add_argument('--output_dir',type=str,help='path to the output directory')
    parser.add_argument('--batch_size',type=int,help='batch size')
    parser.add_argument('--epochs',type=int,help='number of epochs')
    parser.add_argument('--lr_VFL',type=float,help='learning rate')
    parser.add_argument('--lr_VIB',type=float,help='learning rate')
    parser.add_argument('--seed',type=int,help='random seed')
    parser.add_argument('--dataset',choices=['mnist','cifar100','cifar10'],type=str,help='dataset')
    parser.add_argument('--log_small_epochs',type=int,help='log small epochs')
    parser.add_argument('--K',type=int,help='dimension of encoding Z')
    parser.add_argument('--beta',type=float,help='beta')
    parser.add_argument('--num_avg',type=int,help='the number of samples when perform multi-shot prediction')
    parser.add_argument('--rate',type=float,help='rate')
    parser.add_argument('--noise', type=str, help='noise type')
    parser.add_argument('--gaussian_noise', type=float, help='gaussian noise')
    parser.add_argument('--InfoNet_config', type=str, required=False, help='Path to the config file')
    parser.add_argument('--checkpoint', type=str, required=False, help='Path to the model checkpoint')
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
    args=parser_args()
    config=load_yaml(args.config)
    args=merge_arg(args,config)
    device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    gaussian_noise = args.gaussian_noise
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
    train_data,test_data=get_dataloader_missing(args.dataset,args.batch_size,args.rate)
    if args.dataset == 'mnist':
        num_channels = 1
        num_labels = 10
        threhd = 0.29
    elif args.dataset == 'cifar100':
        num_channels = 3
        num_labels = 100
        threhd = 0.221
    elif args.dataset == 'cifar10':
        num_channels = 3
        num_labels = 10
        threhd = 0.252
    elif args.dataset == 'fmnist':
        num_channels = 1
        num_labels = 10
        threhd = 0.3353
    else:
        raise NotImplementedError
    sub_model_1=SubModel(num_channels).to(device)
    sub_model_2=SubModel(num_channels).to(device)
    classifier=Classifier(args.K,num_labels).to(device)
    optimizer1 = optim.Adam([{"params": sub_model_1.parameters()}, {"params": classifier.parameters()}],
                            lr=args.lr_VFL)
    optimizer2 = optim.Adam(sub_model_2.parameters(), lr=args.lr_VFL)
    VIB=ToyNet(4096,args.K).to(device)
    optimizer_VIB=optim.Adam(VIB.parameters(),lr=args.lr_VIB,betas=(0.5,0.999))
    VIB.weight_init()
    toy_net_ema=Weight_EMA_Update(VIB,VIB.state_dict(),decay=0.999)
    scheduler=optim.lr_scheduler.ExponentialLR(optimizer_VIB,gamma=0.97)
    accs=[]
    mAPs=[]
    start_epoch=1
    model = load_model(args.InfoNet_config, args.checkpoint)
    for epoch in range(start_epoch,args.epochs+1):
        all_acc=0
        all_label_loss=0
        all_info_loss=0
        all_total_loss=0
        print('Epoch:{}'.format(epoch))
        for small_epoch,(data,label) in enumerate(train_data):
            sub_model_1.train()
            sub_model_2.train()
            classifier.train()
            VIB.train()
            toy_net_ema.model.train()
            data=data.to(device)
            label=label.to(device)
            optimizer1.zero_grad()
            optimizer2.zero_grad()
            optimizer_VIB.zero_grad()
            maxsize = label.shape[0]
            sub_data_1 = data[0:(maxsize // 2), :, :, :]
            sub_data_2 = data[(maxsize // 2):maxsize, :, :, :]
            sub_feature_1 = sub_model_1(sub_data_1).view(maxsize // 2, -1)
            sub_feature_2 = sub_model_2(sub_data_2).view(maxsize - maxsize // 2, -1)
            (mu_1, std_1), _ = VIB(sub_feature_1)
            sub_simple_feature_1 = reparametrize(mu_1, std_1)
            (mu_2, std_2), _ = VIB(sub_feature_2)
            sub_simple_feature_2 = reparametrize(mu_2, std_2)

            X1 = sub_data_1.clone().detach()
            Y1 = sub_simple_feature_1.clone().detach()
            pred_xy1 = compute_smi_mean(X1, Y1, model, seq_len=128, proj_num=128, batchsize=32)
            mi_lb1 = pred_xy1.item()
            if mi_lb1 > threhd:
                sub_simple_feature_1 = add_gaussian_noise(sub_simple_feature_1, gaussian_noise, device, args.noise).to(
                    device)

            X2 = sub_data_2.clone().detach()
            Y2 = sub_simple_feature_2.clone().detach()
            pred_xy2 = compute_smi_mean(X2, Y2, model, seq_len=128, proj_num=128, batchsize=32)
            mi_lb2 = pred_xy2.item()
            if mi_lb2 > threhd:
                sub_simple_feature_2 = add_gaussian_noise(sub_simple_feature_2, gaussian_noise, device, args.noise).to(
                    device)

            simple_feature = torch.cat((sub_simple_feature_1, sub_simple_feature_2), dim=0)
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

        all_acc=0
        all_label_loss=0
        all_info_loss=0
        all_total_loss=0
        total_num=0
        izy_bound=0
        izx_bound=0
        pred_label=[]
        true_label=[]
        count1 = 0
        for small_epoch,(data,label) in enumerate(test_data):
            count1 += 1
            sub_model_1.eval()
            sub_model_2.eval()
            classifier.eval()
            VIB.eval()
            toy_net_ema.model.eval()
            data=data.to(device)
            label=label.to(device)

            sub_data = data[:, :, :, :]
            if count1 % 2 == 1:
                sub_feature = sub_model_1(sub_data).view(1, -1)
            else:
                sub_feature = sub_model_2(sub_data).view(1, -1)

            (mu_1, std_1), _ = VIB(sub_feature)
            sub_simple_feature_1 = reparametrize(mu_1, std_1)
            classes = classifier(sub_simple_feature_1)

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
            pred_label.append(classes.argmax(dim=1).cpu().numpy())
            true_label.append(label.cpu().numpy())
        mAPs.append(compute_mAP(np.concatenate(true_label), np.concatenate(pred_label), num_labels))
        logging.info('Epoch: {}-test, Total_Loss: {:.4f}, Acc: {:.4f},mPA:{:.4f}, Label_Loss: {:.4f}, Info_Loss: {:.4f}, IZY: {:.2f}, IZX: {:.2f}'.format(epoch,all_total_loss/total_num,all_acc/total_num,mAPs[-1],all_label_loss/total_num,all_info_loss/total_num,izy_bound/total_num,izx_bound/total_num))
        accs.append(all_acc/total_num)
    logging.info('Best Acc: {:.4f}, mAP is {:.4f}'.format(max(accs),mAPs[np.argmax(accs)]))
    save_lists_to_excel(accs, mAPs, os.path.join(log_dir, 'result.xlsx'))


if __name__ == '__main__':
    main()