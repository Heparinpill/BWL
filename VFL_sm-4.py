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
from models.VFL_models import SubModel, Classifier, ClassifierForLia
from utils import setup_seed, get_dataloader
import pandas as pd
from Code.models.model_sets import ResNet,ResNet18

def save_lists_to_excel(list1, list2, filename):
    # 创建一个字典，其中键是列名，值是列表中的数据
    data = {'List1': list1, 'List2': list2}

    # 使用 Pandas 创建一个数据帧(dataframe)
    df = pd.DataFrame(data)

    # 将数据帧写入 Excel 文件
    df.to_excel(filename, index=False)

def parse_args():
    parser=argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--config',type=str,default='configs/VFL_sm-4.yaml',help='path to the config file')
    parser.add_argument('--output_dir',type=str,help='path to the output directory')
    parser.add_argument('--batch_size',type=int,help='batch size')
    parser.add_argument('--epochs',type=int,help='number of epochs')
    parser.add_argument('--lr',type=float,help='learning rate')
    parser.add_argument('--seed',type=int,help='random seed')
    parser.add_argument('--dataset',choices=['mnist','cifar100','cifar10'],type=str,help='dataset')
    parser.add_argument('--log_small_epochs',type=int,help='log small epochs')
    parser.add_argument('--log_iters',type=int,help='log iters')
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
    logging.basicConfig(filename=os.path.join(log_dir, 'VFL-4.log'), level=logging.INFO,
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
    sub_model_1=ResNet18(num_labels,num_channels).to(device)
    sub_model_1_1 = ResNet18(num_labels, num_channels).to(device)
    sub_model_2=ResNet18(num_labels,num_channels).to(device)
    sub_model_3=ResNet18(num_labels,num_channels).to(device)
    sub_model_4=ResNet18(num_labels,num_channels).to(device)
    classifier2 = ClassifierForLia(5 * num_labels, num_labels).to(device)
    classifier1=ClassifierForLia(4 * num_labels, num_labels).to(device)
    optimizer1 = optim.Adam([{"params": sub_model_1.parameters()}, {"params": classifier1.parameters()}],
                            lr=args.lr)
    optimizer2 = optim.Adam([{"params": sub_model_2.parameters()}, {"params": sub_model_3.parameters()}, {"params": sub_model_4.parameters()}],
                            lr=args.lr)
    optimizer3 = optim.Adam([{"params": sub_model_1_1.parameters()}, {"params": classifier2.parameters()}],
                            lr=args.lr)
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
        all_loss2 = 0
        all_acc2 = 0
        for data,label in train_data:
            sub_model_1.train()
            sub_model_1_1.train()
            sub_model_2.train()
            sub_model_3.train()
            sub_model_4.train()
            classifier1.train()
            classifier2.train()
            data=data.to(device)
            label=label.to(device)
            optimizer1.zero_grad()
            optimizer2.zero_grad()
            optimizer3.zero_grad()
            sub_data_1=data[:,:,13:16,0:16]
            sub_data_1_1 = data[:, :, 0:16, 0:16]
            sub_data_2=data[:,:,0:16,16:32]
            sub_data_3=data[:,:,16:32,0:16]
            sub_data_4=data[:,:,16:32,16:32]
            sub_feature_1=sub_model_1(sub_data_1).view(label.shape[0],-1)
            sub_feature_2=sub_model_2(sub_data_2).view(label.shape[0],-1)
            sub_feature_3=sub_model_3(sub_data_3).view(label.shape[0],-1)
            sub_feature_4=sub_model_4(sub_data_4).view(label.shape[0],-1)
            feature=torch.cat((sub_feature_1,sub_feature_2,sub_feature_3,sub_feature_4),dim=1)
            classes=classifier1(feature)
            loss1=torch.nn.functional.cross_entropy(classes,label).div(math.log(2))
            acc=(classes.argmax(dim=1)==label).float().mean()
            all_loss+=loss1.item()
            all_acc+=acc.item()
            if flag:
                sub_global_acc.append(acc.item())
                sub_global_loss.append(loss1.item())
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
            loss1.backward()
            optimizer1.step()
            optimizer2.step()
            optimizer3.zero_grad()
            sub_feature_1_1 = sub_model_1(sub_data_1_1).view(label.shape[0], -1)
            feature2 = torch.cat((sub_feature_1_1, feature.detach()), dim=1)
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


            small_epoch+=1

        all_loss = 0
        all_acc = 0
        data_num=0
        pred_label=[]
        true_label=[]
        for data,label in test_data:
            sub_model_1.eval()
            sub_model_1_1.eval()
            sub_model_2.eval()
            sub_model_3.eval()
            sub_model_4.eval()
            classifier2.eval()
            data=data.to(device)
            label=label.to(device)
            sub_data_1=data[:,:,13:16,0:16]
            sub_data_1_1 = data[:, :, 0:16, 0:16]
            sub_data_2=data[:,:,0:16,16:32]
            sub_data_3=data[:,:,16:32,0:16]
            sub_data_4=data[:,:,16:32,16:32]
            sub_feature_1=sub_model_1(sub_data_1).view(label.shape[0],-1)
            sub_feature_1_1 = sub_model_1(sub_data_1_1).view(label.shape[0], -1)
            sub_feature_2=sub_model_2(sub_data_2).view(label.shape[0],-1)
            sub_feature_3=sub_model_3(sub_data_3).view(label.shape[0],-1)
            sub_feature_4=sub_model_4(sub_data_4).view(label.shape[0],-1)
            feature=torch.cat((sub_feature_1_1, sub_feature_1,sub_feature_2,sub_feature_3,sub_feature_4),dim=1)
            classes=classifier2(feature)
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
    '''excel_path = os.path.join(log_dir, 'result.xlsx')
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
    plt.show()'''



if __name__ == '__main__':
    main()