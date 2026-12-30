import argparse
import logging
import os

import math
import torch
from torch import optim
from torch.autograd import Variable

from configs import load_yaml, merge_arg
from models.VIB import ToyNet, Weight_EMA_Update
from utils import setup_seed, get_dataloader

def parse_args():
    parser = argparse.ArgumentParser(description='TOY VIB')
    parser.add_argument('--config', type=str, default='configs/train_VIB.yaml', help='path to the config file')
    parser.add_argument('--epochs', default=200, type=int, help='epoch size')
    parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')
    parser.add_argument('--beta', default=1e-3, type=float, help='beta')
    parser.add_argument('--K', default=256, type=int, help='dimension of encoding Z')
    parser.add_argument('--seed', default=1, type=int, help='random seed')
    parser.add_argument('--num_avg', default=12, type=int, help='the number of samples when\
                perform multi-shot prediction')
    parser.add_argument('--batch_size', default=100, type=int, help='batch size')
    parser.add_argument('--dataset', default='mnist', type=str, help='dataset name')
    parser.add_argument('--output_dir', default='summary', type=str, help='summary directory path')
    args = parser.parse_args()
    return args

def main():
    args=parse_args()
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config=load_yaml(args.config)
    args=merge_arg(args,config)
    output_dir=args.output_dir
    log_dir=os.path.join(output_dir,'logs')
    os.makedirs(log_dir,exist_ok=True)
    args_save_path=os.path.join(log_dir,'args.log')
    logging.basicConfig(filename=os.path.join(log_dir, 'train_VIB.log'), level=logging.INFO,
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
    toy_net=ToyNet(num_channels*32*32,args.K).to(device)
    toy_net.weight_init()
    toy_net_ema=Weight_EMA_Update(toy_net,toy_net.state_dict(),decay=0.999)
    optimizer=optim.Adam(toy_net.parameters(),lr=args.lr,betas=(0.5,0.999))
    scheduler=optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.97)
    history = dict()
    history['avg_acc'] = 0.
    history['info_loss'] = 0.
    history['class_loss'] = 0.
    history['total_loss'] = 0.
    history['epoch'] = 0
    history['iter'] = 0
    start_epoch=1
    for epoch in range(start_epoch,args.epochs):
        print('Epoch:{}'.format(epoch))
        for small_epoch, (data, label) in enumerate(train_data):
            toy_net.train()
            toy_net_ema.model.train()
            data=data.to(device)
            label=label.to(device)
            optimizer.zero_grad()
            (mu,std),logit=toy_net(data)
            class_loss=torch.nn.functional.cross_entropy(logit,label).div(math.log(2))
            info_loss=-0.5*(1+2*std.log()-mu.pow(2)-std.pow(2)).sum(1).mean().div(math.log(2))
            total_loss=class_loss+args.beta*info_loss

            izy_bound = math.log(10, 2) - class_loss
            izx_bound = info_loss

            total_loss.backward()
            optimizer.step()
            toy_net_ema.update(toy_net.state_dict())

            prediction = torch.nn.functional.softmax(logit, dim=1).max(1)[1]
            accuracy = torch.eq(prediction, label).float().mean()

            if args.num_avg!= 0 :
                    _, avg_soft_logit = toy_net(data,args.num_avg)
                    avg_prediction = avg_soft_logit.max(1)[1]
                    avg_accuracy = torch.eq(avg_prediction,label).float().mean()
            else : avg_accuracy = Variable(torch.zeros(accuracy.size()))

            if small_epoch % 100 == 0:
                print('i:{} IZY:{:.2f} IZX:{:.2f}'
                      .format(small_epoch*args.batch_size, izy_bound, izx_bound), end=' ')
                print('acc:{:.4f} avg_acc:{:.4f}'
                      .format(accuracy, avg_accuracy), end=' ')
                print('err:{:.4f} avg_err:{:.4f}'
                      .format(1 - accuracy, 1 - avg_accuracy))

        if epoch%2==0:
            scheduler.step()

        class_loss = 0
        info_loss = 0
        total_loss = 0
        izy_bound = 0
        izx_bound = 0
        correct = 0
        avg_correct = 0
        total_num = 0
        for small_epoch, (data,label) in enumerate(test_data):
            toy_net.eval()
            toy_net_ema.model.eval()
            data=data.to(device)
            label=label.to(device)
            (mu,std),logit=toy_net(data)
            class_loss+=torch.nn.functional.cross_entropy(logit,label).div(math.log(2))
            info_loss+=-0.5*(1+2*std.log()-mu.pow(2)-std.pow(2)).sum().mean().div(math.log(2))
            total_loss+=class_loss+args.beta*info_loss
            total_num+=label.size(0)

            izy_bound += math.log(10, 2) - class_loss
            izx_bound += info_loss

            prediction = torch.nn.functional.softmax(logit, dim=1).max(1)[1]
            correct += torch.eq(prediction,label).float().sum()

            if args.num_avg != 0 :
                _, avg_soft_logit = toy_net_ema.model(data,args.num_avg)
                avg_prediction = avg_soft_logit.max(1)[1]
                avg_correct += torch.eq(avg_prediction,label).float().sum()
            else :
                avg_correct = Variable(torch.zeros(correct.size()))

        accuracy = correct / total_num
        avg_accuracy = avg_correct / total_num

        izy_bound /= total_num
        izx_bound /= total_num
        class_loss /= total_num
        info_loss /= total_num
        total_loss /= total_num

        print('[TEST RESULT]')
        print('epoch:{} IZY:{:.2f} IZX:{:.2f}'
              .format(epoch, izy_bound, izx_bound), end=' ')
        print('acc:{:.4f} avg_acc:{:.4f}'
              .format(accuracy, avg_accuracy), end=' ')
        print('err:{:.4f} avg_erra:{:.4f}'
              .format(1 - accuracy, 1 - avg_accuracy))
        print()

        if history['avg_acc'] < avg_accuracy:
            history['avg_acc'] = avg_accuracy
            history['class_loss'] = class_loss
            history['info_loss'] = info_loss
            history['total_loss'] = total_loss
            history['epoch'] = epoch

    print('Best Result')
    print('avg_acc:{:.4f} class_loss:{:.4f} info_loss:{:.4f} total_loss:{:.4f} epoch:{}'.format(history['avg_acc'],history['class_loss'],history['info_loss'],history['total_loss'],history['epoch']))




if __name__ == '__main__':
    main()