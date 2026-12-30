import argparse
import logging
import os

import math
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import average_precision_score
from torch import optim, autograd
from torch.autograd import Variable

from configs import load_yaml, merge_arg
from models.VFL_models import SubModel, Classifier, SubModelForLia, ClassifierForLia
from models.VIB import ToyNet, Weight_EMA_Update
from InfoNet.infer import compute_smi_mean, load_model
from utils import setup_seed, get_dataloader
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
    parser.add_argument('--config',type=str,default='configs/lia_direct+InfoNet+VIB_HFL.yaml',help='path to the config file')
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
    parser.add_argument('--log_iters',type=int,help='log iters')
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
    train_data,test_data=get_dataloader(args.dataset,args.batch_size)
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
    else:
        raise NotImplementedError
    sub_model_1 = SubModelForLia(num_channels, num_labels).to(device)
    sub_model_2 = SubModelForLia(num_channels, num_labels).to(device)
    classifier = ClassifierForLia(num_labels, num_labels).to(device)
    optimizer1 = optim.SGD([{"params": sub_model_1.parameters()}, {"params": classifier.parameters()}],lr=args.lr_VFL)

    optimizer2 = optim.SGD(sub_model_2.parameters(), lr=args.lr_VFL)
    VIB=ToyNet(num_labels,num_labels).to(device)
    optimizer_VIB=optim.Adam(VIB.parameters(),lr=args.lr_VIB,betas=(0.5,0.999))
    VIB.weight_init()
    toy_net_ema=Weight_EMA_Update(VIB,VIB.state_dict(),decay=0.999)
    scheduler=optim.lr_scheduler.ExponentialLR(optimizer_VIB,gamma=0.97)
    inferred_correct = 0
    inferred_wrong = 0
    loss_fun = torch.nn.CrossEntropyLoss()
    sum=0
    model = load_model(args.InfoNet_config, args.checkpoint).to(device)
    for small_epoch, (data, label) in enumerate(train_data):
        sub_model_1.train()
        sub_model_2.train()
        classifier.train()
        VIB.train()
        toy_net_ema.model.train()
        data = data.to(device)
        label = label.to(device)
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

        classes = torch.cat((sub_simple_feature_1, sub_simple_feature_2), dim=0)
        label_loss = loss_fun(classes, label)
        info_loss_1 = -0.5 * (1 + 2 * std_2.log() - mu_2.pow(2) - std_2.pow(2)).sum(1).mean().div(math.log(2))
        info_loss = info_loss_1
        total_loss = label_loss + args.beta * info_loss
        total_loss.backward(retain_graph=True)
        grad_output_bottom_model_a = autograd.grad(total_loss, sub_feature_1, retain_graph=True)[0]
        grad_output_bottom_model_b = autograd.grad(total_loss, sub_feature_2, retain_graph=True)[0]
        model_all_layers_grads_list = [grad_output_bottom_model_a, grad_output_bottom_model_b]
        grad_output_bottom_model_a, grad_output_bottom_model_b = tuple(model_all_layers_grads_list)
        for sample_id in range(len(grad_output_bottom_model_b)):
            grad_per_sample = grad_output_bottom_model_b[sample_id]
            sum += 1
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
        optimizer_VIB.step()
        toy_net_ema.update(VIB.state_dict())
    logging.info('Inferred correct accuracy: {}, Inferred wrong accuracy: {}'.format(inferred_correct/(inferred_correct+inferred_wrong), inferred_wrong/(inferred_correct+inferred_wrong)))












if __name__ == '__main__':
    main()