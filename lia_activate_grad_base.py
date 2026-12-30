import argparse
import logging
import os
import time

import math
import numpy as np
import torch
from torch import optim
from torch.backends import cudnn
from matplotlib import pyplot as plt
from configs import load_yaml, merge_arg
from models.VFL_models import SubModelForLia, ClassifierForLia, Classifier
from Code.models.model_sets import ResNet,ResNet18
from Code.my_utils.utils import  BasicBlock
from package_lia import my_optimizers
from package_lia.my_utils import AverageMeter, accuracy
from utils import setup_seed, get_dataloader, get_dataloader_for_mc, get_dataloader_for_mc_new
from sklearn.metrics import average_precision_score
import pandas as pd

def save_lists_to_excel(list1, list2, filename):
    # 创建一个字典，其中键是列名，值是列表中的数据
    data = {'List1': list1, 'List2': list2}

    # 使用 Pandas 创建一个数据帧(dataframe)
    df = pd.DataFrame(data)

    # 将数据帧写入 Excel 文件
    df.to_excel(filename, index=False)
def interleave_offsets(batch, nu):
    groups = [batch // (nu + 1)] * (nu + 1)
    for x in range(batch - sum(groups)):
        groups[-x - 1] += 1
    offsets = [0]
    for g in groups:
        offsets.append(offsets[-1] + g)
    assert offsets[-1] == batch
    return offsets

def interleave(xy, batch):
    nu = len(xy) - 1
    offsets = interleave_offsets(batch, nu)
    xy = [[v[offsets[p]:offsets[p + 1]] for p in range(nu + 1)] for v in xy]
    for i in range(1, nu + 1):
        xy[0][i], xy[i][i] = xy[i][i], xy[0][i]
    return [torch.cat(v, dim=0) for v in xy]

def validate(sub_model_2,valloader, model, criterion, device):
    losses = AverageMeter()
    top1 = AverageMeter()
    topk = AverageMeter()
    precision = AverageMeter()
    recall = AverageMeter()

    # switch to evaluate mode
    model.eval()

    end = time.time()
    with (torch.no_grad()):
        for batch_idx, (inputs, targets) in enumerate(valloader):
            # in vertical federated learning scenario, attacker(party A) only has part of features, i.e. half of the img
            inputs =sub_model_2(inputs[:,:,16:32,:].to(device))

            inputs, targets = inputs.to(device), targets.to(device)
            # compute output
            inputs = inputs.type(torch.float)
            outputs = model(inputs)
            targets = targets.type(torch.long)
            loss = criterion(outputs, targets)

            # measure accuracy and record loss
            prec1, preck = accuracy(outputs, targets, topk=(1, 5))

            losses.update(loss.item(), inputs.size(0))
            top1.update(prec1.item(), inputs.size(0))
            topk.update(preck.item(), inputs.size(0))

            # print('one batch done')
    logging.info("Dataset Overall Statistics:")
    logging.info("top 1 accuracy:{}, top {} accuracy:{}".format(top1.avg, 5, topk.avg))
    return losses.avg, top1.avg , topk.avg


def train(sub_model_2,labeled_trainloader,unlabeled_trainloader,model,optimizer,ema_optimizer,criterion,epoch,device,num_classes):
    losses = AverageMeter()
    losses_x = AverageMeter()
    losses_u = AverageMeter()
    ws = AverageMeter()

    labeled_train_iter = iter(labeled_trainloader)
    unlabeled_train_iter = iter(unlabeled_trainloader)

    model.train()
    val_iteration=1024
    for batch_idx in range(val_iteration):
        try:
            inputs_x, targets_x = next(labeled_train_iter)
            # inputs_x, targets_x = labeled_trainloader.dataset[batch_idx]
        except StopIteration:
            labeled_train_iter = iter(labeled_trainloader)
            inputs_x, targets_x = next(labeled_train_iter)
        try:
            inputs_u, _ = next(unlabeled_train_iter)
        except StopIteration:
            unlabeled_train_iter = iter(unlabeled_trainloader)
            inputs_u, _ = next(unlabeled_train_iter)

        # in vertical federated learning scenario, attacker(party A) only has part of features, i.e. half of the img.
        inputs_x = sub_model_2(inputs_x[:,:,16:32,:].to(device))
        inputs_u = sub_model_2(inputs_u[:,:,16:32,:].to(device))
        inputs_x = inputs_x.type(torch.float)
        inputs_u = inputs_u.type(torch.float)

        batch_size = inputs_x.size(0)

        # Transform label to one-hot
        targets_x = targets_x.view(-1, 1).type(torch.long)
        targets_x = torch.zeros(batch_size, num_classes).scatter_(1, targets_x, 1)

        inputs_x, targets_x = inputs_x.to(device), targets_x.to(device)
        inputs_u = inputs_u.to(device)

        with torch.no_grad():
            targets_x.view(-1, 1).type(torch.long)  # compute guessed labels of unlabel samples
            outputs_u = model(inputs_u)
            p = torch.softmax(outputs_u, dim=1)
            pt = p ** (1 / 0.8)
            targets_u = pt / pt.sum(dim=1, keepdim=True)
            targets_u = targets_u.detach()

        # mixup
        all_inputs = torch.cat([inputs_x, inputs_u], dim=0)
        all_targets = torch.cat([targets_x, targets_u], dim=0)

        l = np.random.beta(0.75, 0.75)

        l = max(l, 1 - l)

        idx = torch.randperm(all_inputs.size(0))

        input_a, input_b = all_inputs, all_inputs[idx]
        target_a, target_b = all_targets, all_targets[idx]

        mixed_input = l * input_a + (1 - l) * input_b
        mixed_target = l * target_a + (1 - l) * target_b

        # interleave labeled and unlabeled samples between batches to get correct batch norm calculation
        mixed_input = list(torch.split(mixed_input, batch_size))
        mixed_input = interleave(mixed_input, batch_size)

        logits = [model(mixed_input[0])]
        for input in mixed_input[1:]:
            logits.append(model(input))

        # put interleaved samples back
        logits = interleave(logits, batch_size)
        logits_x = logits[0]
        logits_u = torch.cat(logits[1:], dim=0)

        Lx, Lu, w = criterion(logits_x, mixed_target[:batch_size], logits_u, mixed_target[batch_size:],
                              epoch + batch_idx / val_iteration)

        loss = Lx + w * Lu

        # record loss
        losses.update(loss.item(), inputs_x.size(0))
        losses_x.update(Lx.item(), inputs_x.size(0))
        losses_u.update(Lu.item(), inputs_x.size(0))
        ws.update(w, inputs_x.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema_optimizer.step()

    return losses.avg, losses_x.avg, losses_u.avg

def linear_rampup(current, rampup_length=50):
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current / rampup_length, 0.0, 1.0)
        return float(current)

class SemiLoss(object):
    def __call__(self, outputs_x, targets_x, outputs_u, targets_u, epoch):
        probs_u = torch.softmax(outputs_u, dim=1)

        Lx = -torch.mean(torch.sum(torch.nn.functional.log_softmax(outputs_x, dim=1) * targets_x, dim=1))
        Lu = torch.mean((probs_u - targets_u) ** 2)

        return Lx, Lu, 50 * linear_rampup(epoch)

class WeightEMA(object):
    def __init__(self, model, ema_model, alpha=0.999):
        self.model = model
        self.ema_model = ema_model
        self.alpha = alpha
        self.params = list(model.state_dict().values())
        self.ema_params = list(ema_model.state_dict().values())
        self.wd = 0.02 * 0.002

        for param, ema_param in zip(self.params, self.ema_params):
            param.data.copy_(ema_param.data)

    def step(self):
        one_minus_alpha = 1.0 - self.alpha
        for param, ema_param in zip(self.params, self.ema_params):
            ema_param = ema_param.type(torch.float)
            ema_param.mul_(self.alpha)
            ema_param.add_(param * one_minus_alpha)
            # customized weight decay
            param = param.type(torch.float)
            param.mul_(1 - self.wd)


def parse_args():
    parser=argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--config',type=str,default='configs/lia_activate_grad_base.yaml',help='path to the config file')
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

def add_gaussian_noise(tensor, alpha,device,noise):
    if noise=='gaussian':
        noise = torch.randn(tensor.size()) * alpha
    elif noise=='laplace':
        noise=torch.distributions.laplace.Laplace(0,alpha).sample(tensor.size())
    noise=noise.to(tensor.device)
    tensor=tensor.to(device)
    noisy_tensor = tensor + noise
    return noisy_tensor.to(device)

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
    sub_model_1 = ResNet18(num_labels,num_channels).to(device)
    sub_model_2 = ResNet18(num_labels,num_channels).to(device)

    sub_model_3 = ResNet18(num_labels,num_channels).to(device)
    classifier1 = ClassifierForLia(2*num_labels,num_labels).to(device)
    classifier2 = ClassifierForLia(3 * num_labels, num_labels).to(device)
    optimizer1 = optim.Adam([{"params": sub_model_1.parameters()}, {"params": classifier1.parameters()}],
                            lr=args.lr)
    optimizer2 = optim.Adam(sub_model_2.parameters(), lr=args.lr)

    optimizer3 = optim.Adam([{"params": sub_model_3.parameters()}, {"params": classifier2.parameters()}],
                           lr=args.lr)
    start_epoch=1
    best_acc=0
    best_sub_model_2=ResNet18(num_labels,num_channels).to(device)
    accs = []
    mAPs = []
    global_iter = 0
    global_loss = []
    global_acc = []
    sub_global_loss = []
    sub_global_acc = []
    flag = True
    log_iters = 100
    sub_log_iter = log_iters // 100


    for epoch in range(start_epoch,args.epochs+1):
        small_epoch = 1
        all_loss1=0
        all_acc1=0
        all_loss2 = 0
        all_acc2 = 0

        print('Epoch:{}'.format(epoch))
        for data,label in train_data:

            feature_by_label = [[] for _ in range(10)]

            sub_model_1.train()
            sub_model_2.train()
            sub_model_3.train()
            classifier1.train()
            classifier2.train()
            data=data.to(device)
            label=label.to(device)


            optimizer1.zero_grad()
            optimizer2.zero_grad()
            optimizer3.zero_grad()
            sub_data_1=data[:,:,13:16,:]
            sub_data_2=data[:,:,16:32,:]
            sub_data_3 = data[:, :, 0:16, :]
            sub_feature_1=sub_model_1(sub_data_1).view(label.shape[0],-1)
            sub_feature_2=sub_model_2(sub_data_2).view(label.shape[0],-1)

            feature1=torch.cat((sub_feature_1,sub_feature_2),dim=1)
            classes1=classifier1(feature1)
            loss1 = torch.nn.functional.cross_entropy(classes1, label).div(math.log(2))


            total_loss = loss1
            acc1=(classes1.argmax(dim=1)==label).float().mean()
            all_loss1+=total_loss.item()
            all_acc1+=acc1.item()

            if flag:
                sub_global_acc.append(acc1.item())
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
                logging.info('Epoch: {}-train_VFL1, Processing: {}/{}, Loss: {:.4f}, Acc: {:.4f}'.format(epoch,small_epoch*args.batch_size,len(train_data)*args.batch_size,all_loss1/args.log_small_epochs,all_acc1/args.log_small_epochs))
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
                logging.info('Epoch: {}-train_VFL2, Processing: {}/{}, Loss: {:.4f}, Acc: {:.4f}'.format(epoch, small_epoch * args.batch_size, len(train_data) * args.batch_size, all_loss2 / args.log_small_epochs,all_acc2 / args.log_small_epochs))
                all_loss2 = 0
                all_acc2 = 0
            loss2.backward()
            optimizer3.step()
            small_epoch+=1

        all_loss = 0
        all_acc = 0
        data_num=0
        pred_label = []
        true_label = []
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
            feature=torch.cat((sub_feature_3,sub_feature_1,sub_feature_2),dim=1)
            classes=classifier2(feature)
            loss=torch.nn.functional.cross_entropy(classes,label,reduction='sum').div(math.log(2))
            acc=(classes.argmax(dim=1)==label).float().sum()
            all_loss+=loss.item()
            all_acc+=acc.item()
            data_num+=data.shape[0]
            pred_label.append(classes.argmax(dim=1).cpu().numpy())
            true_label.append(label.cpu().numpy())
        mAPs.append(compute_mAP(np.concatenate(true_label), np.concatenate(pred_label), num_labels))
        accs.append(all_acc / data_num)
        logging.info('Epoch: {}-test, Loss: {:.4f}, Acc: {:.4f},mPA:{:.4f}'.format(epoch,all_loss/data_num,all_acc/data_num,mAPs[-1]))
        if all_acc/data_num>best_acc:
            best_acc=all_acc/data_num
            best_sub_model_2.load_state_dict(sub_model_2.state_dict())
    logging.info('Best Acc on test dataset {:.4f}, mAP is {:.4f}'.format(max(accs), mAPs[np.argmax(accs)]))

    excel_path = os.path.join(log_dir, 'result.xlsx')
    save_lists_to_excel(global_loss, global_acc, excel_path)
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