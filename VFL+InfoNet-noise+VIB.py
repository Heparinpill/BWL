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
from models.VFL_models import SubModel, Classifier, SubModelForLia, ClassifierForLia
from models.VIB import ToyNet, Weight_EMA_Update
from InfoNet.infer import estimate_mi, compute_smi_mean, load_model
from utils import setup_seed, get_dataloader
import pandas as pd

def save_lists_to_excel2(list1, list2, filename):
    # 创建一个字典，其中键是列名，值是列表中的数据
    data = {'List1': list1, 'List2': list2}

    # 使用 Pandas 创建一个数据帧(dataframe)
    df = pd.DataFrame(data)

    # 将数据帧写入 Excel 文件
    df.to_excel(filename, index=False)

def save_lists_to_excel1(list1, filename):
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


def reparametrize(mu,std):
    eps=Variable(std.data.new(std.size()).normal_())
    return mu+eps*std

def parser_args():
    parser=argparse.ArgumentParser(description='InfoNet+VIB')
    parser.add_argument('--config',type=str,default='configs/VFL+InfoNet-noise+VIB.yaml',help='path to the config file')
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
    parser.add_argument('--log_iters', type=int, help='log iters')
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
    output_dir=os.path.join(output_dir,str(args.seed))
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
    sub_model_1 = SubModelForLia(num_channels, num_labels).to(device)
    sub_model_2 = SubModelForLia(num_channels, num_labels).to(device)
    classifier = ClassifierForLia(2 * num_labels, num_labels).to(device)
    best_sub_model_2 = SubModelForLia(num_channels, num_labels).to(device)
    optimizer1 = optim.Adam([{"params": sub_model_1.parameters()}, {"params": classifier.parameters()}],
                            lr=args.lr_VFL)
    optimizer2 = optim.Adam(sub_model_2.parameters(), lr=args.lr_VFL)
    VIB=ToyNet(num_labels,num_labels).to(device)
    best_VIB = ToyNet(num_labels, num_labels).to(device)
    optimizer_VIB=optim.Adam(VIB.parameters(),lr=args.lr_VIB,betas=(0.5,0.999))
    VIB.weight_init()
    toy_net_ema=Weight_EMA_Update(VIB,VIB.state_dict(),decay=0.999)
    scheduler=optim.lr_scheduler.ExponentialLR(optimizer_VIB,gamma=0.97)
    start_epoch=1
    best_acc = 0
    global_iter = 0
    global_loss = []
    global_acc = []
    sub_global_loss = []
    sub_global_acc = []
    flag = True
    log_iters = args.log_iters
    sub_log_iter = log_iters // 100
    model = load_model(args.InfoNet_config, args.checkpoint)


    for epoch in range(start_epoch,args.epochs+3):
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
            sub_data_1=data[:,:,0:16,:]
            sub_data_2=data[:,:,16:32,:]
            sub_feature_1=sub_model_1(sub_data_1).view(label.shape[0],-1)
            sub_feature_2=sub_model_2(sub_data_2)
            (mu_2, std_2),_=VIB(sub_feature_2)
            sub_simple_feature_2=reparametrize(mu_2, std_2)

            X = sub_data_2.clone().detach()
            Y = sub_simple_feature_2.clone().detach()
            pred_xy = compute_smi_mean(X, Y, model, seq_len=128, proj_num=128, batchsize=32)
            mi_lb = pred_xy.item()
            if mi_lb > 0.29:
                sub_feature_2 = add_gaussian_noise(sub_feature_2, gaussian_noise, device, args.noise).to(device)
                (mu_2, std_2), _ = VIB(sub_feature_2)
                sub_simple_feature_2 = reparametrize(mu_2, std_2)

            simple_feature = torch.cat((sub_feature_1, sub_simple_feature_2), dim=1)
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
            if flag:
                sub_global_acc.append(acc.item())
                sub_global_loss.append(total_loss.item())
                global_iter += 1
                if global_iter % sub_log_iter == 0:
                    global_loss.append(sum(sub_global_loss) / len(sub_global_loss))
                    global_acc.append(sum(sub_global_acc) / len(sub_global_acc))
                    sub_global_loss = []
                    sub_global_acc = []
            if global_iter == log_iters:
                flag = False
            total_loss.backward()
            optimizer1.step()
            optimizer2.step()
            optimizer_VIB.step()
            toy_net_ema.update(VIB.state_dict())

        if epoch%2==0:
            scheduler.step()


        all_acc = 0
        total_num = 0
        for small_epoch,(data,label) in enumerate(test_data):
            sub_model_1.eval()
            sub_model_2.eval()
            classifier.eval()
            VIB.eval()
            toy_net_ema.model.eval()
            data=data.to(device)
            label=label.to(device)
            sub_data_1=data[:,:,0:16,:]
            sub_data_2=data[:,:,16:32,:]
            sub_feature_1=sub_model_1(sub_data_1)
            sub_feature_2=sub_model_2(sub_data_2).view(label.shape[0],-1)
            (mu_2, std_2),_=VIB(sub_feature_2)
            sub_simple_feature_2=reparametrize(mu_2, std_2)
            simple_feature=torch.cat((sub_feature_1, sub_simple_feature_2), dim=1)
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

    mi = []
    best_sub_model_2.eval()
    best_VIB.eval()

    excel_path = os.path.join(log_dir, 'result.xlsx')
    save_lists_to_excel2(global_loss, global_acc, excel_path)
    x = np.arange(100)
    plt.figure(1)
    plt.subplot(2, 1, 1)
    plt.plot(x, global_loss)
    plt.xlabel('iteration')
    plt.ylabel('loss')
    plt.savefig(os.path.join(log_dir, 'loss.png'))
    plt.subplot(2, 1, 2)
    plt.plot(x, global_acc)
    plt.xlabel('iteration')
    plt.ylabel('acc')
    plt.savefig(os.path.join(log_dir, 'acc.png'))
    plt.show()











if __name__ == '__main__':
    main()