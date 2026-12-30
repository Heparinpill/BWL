import argparse
import logging
import os

import math
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import average_precision_score
from torch import optim, autograd

from configs import load_yaml, merge_arg
from models.VFL_models import SubModel, Classifier, SubModelForLia, ClassifierForLia
from utils import setup_seed, get_dataloader
import pandas as pd

def parse_args():
    parser=argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--config',type=str,default='configs/lia_direct_HFL.yaml',help='path to the config file')
    parser.add_argument('--output_dir',type=str,help='path to the output directory')
    parser.add_argument('--batch_size',type=int,help='batch size')
    parser.add_argument('--epochs',type=int,help='number of epochs')
    parser.add_argument('--lr',type=float,help='learning rate')
    parser.add_argument('--seed',type=int,help='random seed')
    parser.add_argument('--dataset',choices=['mnist','cifar100','cifar10'],type=str,help='dataset')
    parser.add_argument('--log_small_epochs',type=int,help='log small epochs')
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
    else:
        raise NotImplementedError
    sub_model_1=SubModelForLia(num_channels,num_labels).to(device)
    sub_model_2=SubModelForLia(num_channels,num_labels).to(device)
    classifier=ClassifierForLia(num_labels,num_labels).to(device)
    optimizer1 = optim.SGD([{"params": sub_model_1.parameters()}, {"params": classifier.parameters()}],
                            lr=args.lr)
    optimizer2 = optim.SGD(sub_model_2.parameters(), lr=args.lr)
    inferred_correct = 0
    inferred_wrong = 0
    loss_fun=torch.nn.CrossEntropyLoss()
    for data, label in train_data:
        sub_model_1.train()
        sub_model_2.train()
        classifier.train()
        data = data.to(device)
        label = label.to(device)
        optimizer1.zero_grad()
        optimizer2.zero_grad()
        maxsize = label.shape[0]
        sub_data_1 = data[0:(maxsize // 2), :, :, :]
        sub_data_2 = data[(maxsize // 2):maxsize, :, :, :]
        sub_feature_1 = sub_model_1(sub_data_1).view(maxsize // 2, -1)
        sub_feature_2 = sub_model_2(sub_data_2).view(maxsize - maxsize // 2, -1)
        classes = torch.cat((sub_feature_1, sub_feature_2), dim=0)
        loss = loss_fun(classes, label)
        loss.backward(retain_graph=True)
        grad_output_bottom_model_a = autograd.grad(loss,sub_feature_1,retain_graph=True)[0]
        grad_output_bottom_model_b = autograd.grad(loss,sub_feature_2,retain_graph=True)[0]
        model_all_layers_grads_list = [grad_output_bottom_model_a, grad_output_bottom_model_b]
        grad_output_bottom_model_a, grad_output_bottom_model_b = tuple(model_all_layers_grads_list)
        for sample_id in range(len(grad_output_bottom_model_b)):
            grad_per_sample = grad_output_bottom_model_b[sample_id]
            for logit_id in range(len(grad_per_sample)):
                if grad_per_sample[logit_id] < 0:
                    inferred_label = logit_id
                    if inferred_label == label[sample_id]:
                        inferred_correct += 1
                    else:
                        inferred_wrong += 1
                    break
        optimizer1.step()
        optimizer2.step()
    logging.info('Inferred correct accuracy: {}, Inferred wrong accuracy: {}'.format(inferred_correct/(inferred_correct+inferred_wrong), inferred_wrong/(inferred_correct+inferred_wrong)))




if __name__ == '__main__':
    main()