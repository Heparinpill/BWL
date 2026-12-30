import random

import math
import numpy as np
import torch
import torchvision.datasets
from torch import Tensor, nn
from torch.nn import init
from torch.utils.data import random_split
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def get_mnist_dataloader(batch_size):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=True,download=True,transform=transform)
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=False,download=True,transform=transform)
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_fmnist_dataloader(batch_size):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset=torchvision.datasets.FashionMNIST(root='./data/fmnist',train=True,download=True,transform=transform)
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.FashionMNIST(root='./data/fmnist',train=False,download=True,transform=transform)
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_cifar100_dataloader(batch_size):
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    train_dataset=torchvision.datasets.CIFAR100(root='./data/celebA',train=True,download=True,transform=transform)
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.CIFAR100(root='./data/celebA',train=False,download=True,transform=transform)
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_cifar10_dataloader(batch_size):
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    train_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=True,download=True,transform=transform)
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=False,download=True,transform=transform)
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_dataloader(dataset,batch_size):
    if dataset=='mnist':
        train_data,test_data=get_mnist_dataloader(batch_size)
    elif dataset=='cifar100':
        train_data,test_data=get_cifar100_dataloader(batch_size)
    elif dataset=='cifar10':
        train_data,test_data=get_cifar10_dataloader(batch_size)
    elif dataset=='fmnist':
        train_data,test_data=get_fmnist_dataloader(batch_size)
    else:
        raise ValueError('Dataset must be in [mnist,cifar100,cifar10,fmnist], but got {}'.format(dataset))
    return train_data,test_data

def MNISTForCAFE(data_num,test_data_num,batch_size):
    transform = transforms.Compose([
        transforms.Resize((28,28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = torchvision.datasets.MNIST(root='./data/mnist', train=True, download=True, transform=transform)
    train_dataset,_=random_split(train_dataset, [data_num, len(train_dataset) - data_num])
    test_dataset = torchvision.datasets.MNIST(root='./data/mnist', train=False, download=True, transform=transform)
    test_dataset,_=random_split(test_dataset, [test_data_num, len(test_dataset) - test_data_num])
    return train_dataset,test_dataset

def cifar100ForCAFE(data_num,test_data_num,batch_size):
    transform = transforms.Compose([
        transforms.Resize((28,28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    train_dataset = torchvision.datasets.CIFAR100(root='./data/mnist', train=True, download=True, transform=transform)
    train_dataset, _ = random_split(train_dataset, [data_num, len(train_dataset) - data_num])
    test_dataset = torchvision.datasets.CIFAR100(root='./data/mnist', train=False, download=True, transform=transform)
    test_dataset, _ = random_split(test_dataset, [test_data_num, len(test_dataset) - test_data_num])
    return train_dataset,test_dataset

def cifar10ForCAFE(data_num,test_data_num,batch_size):
    transform = transforms.Compose([
        transforms.Resize((28,28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    train_dataset = torchvision.datasets.CIFAR10(root='./data/mnist', train=True, download=True, transform=transform)
    train_dataset, _ = random_split(train_dataset, [data_num, len(train_dataset) - data_num])
    test_dataset = torchvision.datasets.CIFAR10(root='./data/mnist', train=False, download=True, transform=transform)
    test_dataset, _ = random_split(test_dataset, [test_data_num, len(test_dataset) - test_data_num])
    return train_dataset,test_dataset


def get_dataloader_for_CAFE(dataset,data_num,test_data_num,batch_size):
    if dataset=='mnist':
        train_data,test_data=MNISTForCAFE(data_num,test_data_num,batch_size)
    elif dataset=='cifar100':
        train_data,test_data=cifar100ForCAFE(data_num,test_data_num,batch_size)
    elif dataset=='cifar10':
        train_data,test_data=cifar10ForCAFE(data_num,test_data_num,batch_size)
    else:
        raise ValueError('Dataset must be in [mnist,cifar100,cifar10], but got {}'.format(dataset))
    return train_data,test_data

class MNISTForMI(torch.utils.data.Dataset):
    def __init__(self):
        super(MNISTForMI, self).__init__()
        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        self.dataset = torchvision.datasets.MNIST(root='./data/mnist', train=True, download=True)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        X = self.dataset.data[idx]
        X=Image.fromarray(X.numpy(),mode='L')
        X=self.transform(X)
        Y = self.dataset.targets[idx]
        index_random = np.random.randint(0, self.__len__())
        Y_random = self.dataset.targets[index_random]
        return X, Y, Y_random

class cifar10ForMI(torch.utils.data.Dataset):
    def __init__(self):
        super(cifar10ForMI, self).__init__()
        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.dataset = torchvision.datasets.CIFAR10(root='./data/cifar10', train=True, download=True)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        X = self.dataset.data[idx]
        X = Image.fromarray(X)
        X = self.transform(X)
        Y = self.dataset.targets[idx]
        index_random = np.random.randint(0, self.__len__())
        Y_random = self.dataset.targets[index_random]
        return X, Y, Y_random

class cifar100ForMI(torch.utils.data.Dataset):
        def __init__(self):
            super(cifar100ForMI, self).__init__()
            self.transform = transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            self.dataset = torchvision.datasets.CIFAR100(root='./data/cifar100',train=True,download=True)

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            X = self.dataset.data[idx]
            X = Image.fromarray(X)
            X = self.transform(X)
            Y = self.dataset.targets[idx]
            index_random = np.random.randint(0, self.__len__())
            Y_random = self.dataset.targets[index_random]
            return X, Y, Y_random

def get_dataloader_for_MI(dataset,batch_size):
    if dataset=='mnist':
        data=MNISTForMI()
    elif dataset=='cifar100':
        data=cifar100ForMI()
    elif dataset=='cifar10':
        data=cifar10ForMI()
    else:
        raise ValueError('Dataset must be in [mnist,cifar100,cifar10], but got {}'.format(dataset))
    dataloader=torch.utils.data.DataLoader(data,batch_size=batch_size,shuffle=True)
    return dataloader

def weights_init(m):
    if hasattr(m, "weight"):
        m.weight.data.uniform_(-0.5, 0.5)
    if hasattr(m, "bias"):
        m.bias.data.uniform_(-0.5, 0.5)

def label_to_onehot(target, num_classes=100):
    target = torch.unsqueeze(target, 1)
    onehot_target = torch.zeros(target.size(0), num_classes, device=target.device)
    onehot_target.scatter_(1, target, 1)
    return onehot_target

def cross_entropy_for_onehot(pred, target):
    return torch.mean(torch.sum(- target * torch.nn.functional.log_softmax(pred, dim=-1), 1))

def weight_init(m):
    '''
    Usage:
        model = Model()
        model.apply(weight_init)
    '''
    if isinstance(m, torch.nn.Conv2d):
        torch.nn.init.xavier_normal_(m.weight.data)
        if m.bias is not None:
            torch.nn.init.normal_(m.bias.data)
    elif isinstance(m, torch.nn.ConvTranspose2d):
        torch.nn.init.xavier_normal_(m.weight.data)
        if m.bias is not None:
            torch.nn.init.normal_(m.bias.data)
    elif isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_normal_(m.weight.data)
        torch.nn.init.zeros_(m.bias.data)

class optimizer_for_cafe():
    def __init__(self,number_of_workers,data_num,learning_rate,num_labels,beta1=0.9,beta2=0.999,epsilon=1e-7):
        self.lr=learning_rate
        self.beta1=beta1
        self.beta2=beta2
        self.epsilon=epsilon
        self.h_data=[]
        self.v_data=[]
        self.number_of_workers=number_of_workers
        self.num_labels=num_labels
        for worker_index in range(number_of_workers):
            self.h_data.append(torch.nn.Parameter(torch.zeros([data_num,16,32],requires_grad=True)))
            self.v_data.append(torch.nn.Parameter(torch.zeros([data_num,16,32],requires_grad=True)))
        self.h_label=torch.nn.Parameter(torch.zeros([data_num,self.num_labels],requires_grad=True))
        self.v_label=torch.nn.Parameter(torch.zeros([data_num,self.num_labels],requires_grad=True))

    def apply_gradients_data(self,iter,random_lists,gradient,theta):
        theta_new=[]
        temp_lr=self.lr*math.sqrt(1-self.beta2**(iter+1))/(1-self.beta1**(iter+1))
        for worker_index in range(self.number_of_workers):
            h=self.h_data[worker_index][random_lists]
            h=self.beta1*h+(1-self.beta1)*gradient[worker_index]
            v=self.v_data[worker_index][random_lists]
            v=self.beta2*v+(1-self.beta2)*torch.square(gradient[worker_index])
            h_hat=h/(1-self.beta1**(iter+1))
            v_hat=v/(1-self.beta2**(iter+1))
            temp_theta=theta[worker_index]-temp_lr*h_hat/(torch.sqrt(v_hat)+self.epsilon)
            theta_new.append(temp_theta)

            for batch_index in range(len(random_lists)):
                self.h_data[worker_index][random_lists[batch_index], :, :] = h[batch_index, :, :]
                self.v_data[worker_index][random_lists[batch_index], :, :] = v[batch_index, :, :]

        return theta_new

    def apply_gradients_label(self,iter,random_lists,gradient,theta):
        temp_lr=self.lr*math.sqrt(1-self.beta2**(iter+1))/(1-self.beta1**(iter+1))
        h=self.h_label[random_lists]
        h=self.beta1*h+(1-self.beta1)*gradient
        v=self.v_label[random_lists]
        v=self.beta2*v+(1-self.beta2)*torch.square(gradient)
        h_hat=h/(1-self.beta1**(iter+1))
        v_hat=v/(1-self.beta2**(iter+1))
        theta_new=theta-temp_lr*h_hat/(torch.sqrt(v_hat)+self.epsilon)

        for batch_index in range(len(random_lists)):
            self.h_label[random_lists[batch_index], :] = h[batch_index, :]
            self.v_label[random_lists[batch_index], :] = v[batch_index, :]

        return theta_new

def dummy_middle_output_gradient_init(number_of_workers,data_number,feature_space,seed):
    dummy_middle_output_gradient=[]
    for worker_index in range(number_of_workers):
        torch.manual_seed(worker_index+1)
        temp_dummy_middle_output_gradient=torch.rand((data_number,feature_space),requires_grad=True)*(8e-4-(-8e-4))+(-8e-4)
        temp_dummy_middle_output_gradient=torch.nn.Parameter(torch.tensor(temp_dummy_middle_output_gradient))
        dummy_middle_output_gradient.append(temp_dummy_middle_output_gradient)
    torch.manual_seed(seed)
    return dummy_middle_output_gradient

class Optimizer_for_middle_input():
    def __init__(self,number_of_workers,data_number, learning_rate, feature_space=2048, beta1=0.9, beta2=0.999,epsilon=1e-7):
        self.lr=learning_rate
        self.beta1=beta1
        self.beta2=beta2
        self.epsilon=epsilon
        self.h_data=[]
        self.v_data=[]
        self.number_of_workers=number_of_workers
        for worker_index in range(number_of_workers):
            self.h_data.append(torch.nn.Parameter(torch.zeros([data_number,feature_space],requires_grad=True)))
            self.v_data.append(torch.nn.Parameter(torch.zeros([data_number,feature_space],requires_grad=True)))

    def apply_gradients(self, iter, batchsize, random_lists, gradient, theta):
        theta_new=[]
        temp_lr = self.lr * math.sqrt(1 - self.beta2 ** (iter + 1)) / (1 - self.beta1 ** (iter + 1))
        for worker_index in range(self.number_of_workers):
            h=self.h_data[worker_index][random_lists]
            h=self.beta1*h+(1-self.beta1)*gradient[worker_index]
            v=self.v_data[worker_index][random_lists]
            v=self.beta2*v+(1-self.beta2)*torch.square(gradient[worker_index])
            h_hat=h/(1-self.beta1**(iter+1))
            v_hat=v/(1-self.beta2**(iter+1))
            for batch_index in range(batchsize):
                self.h_data[worker_index][random_lists[batch_index], :] = h[batch_index, :]
                self.v_data[worker_index][random_lists[batch_index], :] = v[batch_index, :]

            temp_theta = theta[worker_index] - temp_lr * h_hat / (torch.sqrt(v_hat) + self.epsilon)
            theta_new.append(temp_theta)
        return theta_new

def dummy_middle_input_init(number_of_workers, data_number, feature_space,seed):
    dummy_middle_input = []
    for worker_index in range(number_of_workers):
        torch.manual_seed(worker_index+1)
        temp_dummy_middle_input=torch.rand([data_number, feature_space]) * 8e-2
        temp_dummy_middle_input=torch.nn.Parameter(torch.tensor(temp_dummy_middle_input))
        dummy_middle_input.append(temp_dummy_middle_input)
    torch.manual_seed(seed)
    return dummy_middle_input

def dummy_data_init(number_of_workers, data_number, seed,pretrain = False, true_label = None):
    if pretrain:
        dummy_images = []
        for worker_index in range(number_of_workers):
            temp_dummy_image = np.load('result/VFL+CAFE' + str(worker_index) + '_dummy.npy')
            temp_dummy_image = torch.nn.Parameter(torch.from_numpy(temp_dummy_image))
            dummy_images.append(temp_dummy_image)
        dummy_labels = np.load('result/VFL+CAFE/labels_.npy')
        dummy_labels = torch.nn.Parameter(torch.from_numpy(dummy_labels))
        return dummy_images, dummy_labels

    else:
        dummy_images = []
        for worker_index in range(number_of_workers):
            torch.manual_seed(worker_index+1)
            temp_dummy_image = torch.rand([data_number, 14, 14], requires_grad=True)
            # temp_dummy_image = tf.random.normal(shape=[data_number, 16, 16, 3], seed= n + 1)
            # temp_dummy_image = tf.zeros([data_number, 16, 16, 3])
            # temp_dummy_image = tf.ones([data_number, 16, 16, 3])
            temp_dummy_image = torch.nn.Parameter(temp_dummy_image)
            dummy_images.append(temp_dummy_image)
        torch.manual_seed(seed)
        if true_label == None:
            torch.manual_seed(0)
            dummy_labels=torch.rand([data_number,10],requires_grad=True)
            torch.manual_seed(seed)
            # dummy_labels = tf.random.normal(shape=[data_number, 5], seed= 0)
        else:
            dummy_labels =  true_label
        dummy_labels = torch.nn.Parameter(dummy_labels)
        return dummy_images, dummy_labels

def select_index(iter, data_number, batchsize,seed):
    random.seed(iter)
    random_lists=random.sample(list(range(data_number)),batchsize)
    random.seed(seed)
    return random_lists

def total_variation(image:Tensor):
    total_var=[]
    for i in range(image.shape[0]):
        total_var.append(torch.sum(torch.abs(image[i,:, :, 1:] - image[i,:, :, :-1])) + torch.sum(torch.abs(image[i,:, 1:, :] - image[i,:, :-1, :])))
    return torch.stack(total_var)

def compute_loss(labels, logits):
    return torch.nn.functional.cross_entropy(logits, labels, reduction='sum')

def compute_accuracy(labels, logits):
    predictions = torch.argmax(logits, dim=1)
    return torch.mean(predictions.eq(labels).float())

def take_gradient(number_of_workers, random_lists, real_dataloader, local_net, server):
    true_gradient = []
    local_output = []
    middle_input = []
    middle_output = []
    batch_real_data = []
    real_tv_norm = []
    real_label=[]
    real_data=[]
    temp_data_1=[]
    temp_data_2=[]
    for i in range(len(real_dataloader)):
        temp_data_1.append(real_dataloader[i][0][:,0:14,:])
        temp_data_2.append(real_dataloader[i][0][:, 14:28, :])
        real_label.append(real_dataloader[i][1])
    temp_data_1=torch.stack(temp_data_1)
    temp_data_2=torch.stack(temp_data_2)
    real_data.append(temp_data_1)
    real_data.append(temp_data_2)
    real_label = torch.tensor(real_label)
    label = real_label[random_lists]
    for worker_index in range(number_of_workers):
        temp_data=real_data[worker_index][random_lists]
        temp_middle_input, temp_local_output, temp_middle_output =local_net[worker_index](temp_data)
        middle_input.append(temp_middle_input)
        middle_output.append(temp_middle_output)
        local_output.append(temp_local_output)
        batch_real_data.append(temp_data)

        temp_data=torch.reshape(temp_data,[temp_data.shape[0],-1,14,28])
        temp_tv_norm=total_variation(temp_data)
        temp_tv_norm=torch.mean(temp_tv_norm)
        real_tv_norm.append(temp_tv_norm)

    real_middle_input=torch.cat(middle_input,dim=1)
    real_local_output=torch.cat(local_output,dim=1)
    predict=server(real_local_output)
    loss=compute_loss(label,predict)
    train_acc=compute_accuracy(label, predict)


class BiVariateGaussianDatasetForMI(torch.utils.data.Dataset):

    def __init__(self, d, rho, N):
        super(BiVariateGaussianDatasetForMI, self).__init__()

        cov = torch.eye(2 * d)
        cov[d:2 * d, 0:d] = rho * torch.eye(d)
        cov[0:d, d:2 * d] = rho * torch.eye(d)
        f = torch.distributions.MultivariateNormal(torch.zeros(2 * d), cov)
        Z = f.sample((N,))
        self.X, self.Y = Z[:, :d], Z[:, d:2 * d]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

    def sample_batch(self, batch_size):
        index_joint = np.random.choice(range(self.__len__()), size=batch_size, replace=False)
        index_marginal = np.random.choice(range(self.__len__()), size=batch_size, replace=False)
        return self.X[index_joint], self.Y[index_joint], self.Y[index_marginal]

def MNISTFormc():
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=True,download=True,transform=transform)
    test_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=False,download=True,transform=transform)
    return train_dataset,test_dataset

def FMNISTFormc():
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset=torchvision.datasets.FashionMNIST(root='./data/fmnist',train=True,download=True,transform=transform)
    test_dataset=torchvision.datasets.FashionMNIST(root='./data/fmnist',train=False,download=True,transform=transform)
    return train_dataset,test_dataset
def cifar10Formc():
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    train_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=True,download=True,transform=transform)
    test_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=False,download=True,transform=transform)
    return train_dataset,test_dataset

def cifar100Formc():
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    train_dataset=torchvision.datasets.CIFAR10(root='./data/celebA',train=True,download=True,transform=transform)
    test_dataset=torchvision.datasets.CIFAR10(root='./data/celebA',train=False,download=True,transform=transform)
    return train_dataset,test_dataset

def get_dataloader_for_mc(dataset,batch_size):
    if dataset=='mnist':
        train_dataset,test_dataset=MNISTFormc()
    elif dataset=='cifar10':
        train_dataset,test_dataset=cifar10Formc()
    elif dataset=='cifar100':
        train_dataset,test_dataset=cifar100Formc()
    else:
        raise ValueError('Dataset must be in [mnist,cifar10], but got {}'.format(dataset))
    train_labeled_set,train_unlabeled_set=random_split(train_dataset,[batch_size,len(train_dataset)-batch_size])
    labeled_trainloader=torch.utils.data.DataLoader(train_labeled_set,batch_size=batch_size,shuffle=True)
    unlabeled_trainloader=torch.utils.data.DataLoader(train_unlabeled_set,batch_size=batch_size,shuffle=True)
    test_loader=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    train_complete_trainloader=torch.utils.data.DataLoader(train_dataset,batch_size=1,shuffle=True)
    return labeled_trainloader,unlabeled_trainloader,test_loader,train_complete_trainloader


import torch
from torch.utils.data import DataLoader, random_split, Subset
from collections import defaultdict
import numpy as np


def get_dataloader_for_mc_new(dataset, batch_size):
    if dataset == 'mnist':
        train_dataset, test_dataset = MNISTFormc()
    elif dataset == 'fmnist':
        train_dataset, test_dataset = FMNISTFormc()
    elif dataset == 'cifar10':
        train_dataset, test_dataset = cifar10Formc()
    else:
        raise ValueError('Dataset must be in [mnist,cifar10], but got {}'.format(dataset))

    # 统计每个类别的索引
    label_to_indices = defaultdict(list)
    for idx, (_, label) in enumerate(train_dataset):
        label_to_indices[label].append(idx)

    # 计算每个类别需要的样本数
    num_classes = len(label_to_indices)
    samples_per_class = batch_size // num_classes

    if batch_size % num_classes != 0:
        raise ValueError(f"Batch size {batch_size} is not divisible by number of classes {num_classes}.")

    # 从每个类别中抽取样本
    selected_indices = []
    for label, indices in label_to_indices.items():
        selected_indices.extend(np.random.choice(indices, samples_per_class, replace=False))

    # 创建 `labeled_trainloader`，使得每个label均匀分布
    labeled_trainloader = DataLoader(Subset(train_dataset, selected_indices), batch_size=16, shuffle=True)

    # 创建 `unlabeled_trainloader`，包含除选中的样本外的其他样本
    remaining_indices = list(set(range(len(train_dataset))) - set(selected_indices))
    unlabeled_trainloader = DataLoader(Subset(train_dataset, remaining_indices), batch_size=16, shuffle=True)

    # 创建 `test_loader` 和 `train_complete_trainloader`
    test_loader = DataLoader(test_dataset, batch_size=160, shuffle=False)
    train_complete_trainloader = DataLoader(train_dataset, batch_size=160, shuffle=True)

    return labeled_trainloader, unlabeled_trainloader, test_loader, train_complete_trainloader

def get_mnist_dataloader_missing(batch_size,rate):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=True,download=True,transform=transform)
    random_index_train=random.sample(range(len(train_dataset)),int(len(train_dataset)*rate))
    for index in random_index_train:
        train_dataset.data[index][14:28,:]=torch.zeros(train_dataset.data[index][14:28,:].shape)
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=False,download=True,transform=transform)
    random_index_test=random.sample(range(len(test_dataset)),int(len(test_dataset)*rate))
    for index in random_index_test:
        test_dataset.data[index][14:28,:]=torch.zeros(test_dataset.data[index][14:28,:].shape)
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_fmnist_dataloader_missing(batch_size,rate):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset=torchvision.datasets.FashionMNIST(root='./data/fmnist',train=True,download=True,transform=transform)
    random_index_train=random.sample(range(len(train_dataset)),int(len(train_dataset)*rate))
    for index in random_index_train:
        train_dataset.data[index][14:28,:]=torch.zeros(train_dataset.data[index][14:28,:].shape)
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.FashionMNIST(root='./data/fmnist',train=False,download=True,transform=transform)
    random_index_test=random.sample(range(len(test_dataset)),int(len(test_dataset)*rate))
    for index in random_index_test:
        test_dataset.data[index][14:28,:]=torch.zeros(test_dataset.data[index][14:28,:].shape)
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_cifar100_dataloader_missing(batch_size,rate):
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    train_dataset=torchvision.datasets.CIFAR100(root='./data/celebA',train=True,download=True,transform=transform)
    random_index_train = random.sample(range(len(train_dataset)), int(len(train_dataset) * rate))
    for index in random_index_train:
        train_dataset.data[index][16:32, :,:] = torch.zeros(train_dataset.data[index][16:32, :,:].shape)
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.CIFAR100(root='./data/celebA',train=False,download=True,transform=transform)
    random_index_test = random.sample(range(len(test_dataset)), int(len(test_dataset) * rate))
    for index in random_index_test:
        test_dataset.data[index][16:32, :,:] = torch.zeros(test_dataset.data[index][16:32, :,:].shape)
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_cifar10_dataloader_missing(batch_size,rate):
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    train_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=True,download=True,transform=transform)
    random_index_train = random.sample(range(len(train_dataset)), int(len(train_dataset) * rate))
    for index in random_index_train:
        train_dataset.data[index][16:32, :,:] = torch.zeros(train_dataset.data[index][16:32, :,:].shape)
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=False,download=True,transform=transform)
    random_index_test = random.sample(range(len(test_dataset)), int(len(test_dataset) * rate))
    for index in random_index_test:
        test_dataset.data[index][16:32, :,:] = torch.zeros(test_dataset.data[index][16:32, :,:].shape)
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_dataloader_missing(dataset,batch_size,rate):
    if dataset=='mnist':
        train_data,test_data=get_mnist_dataloader_missing(batch_size,rate)
    elif dataset=='cifar100':
        train_data,test_data=get_cifar100_dataloader_missing(batch_size,rate)
    elif dataset=='cifar10':
        train_data,test_data=get_cifar10_dataloader_missing(batch_size,rate)
    elif dataset=='fmnist':
        train_data,test_data=get_fmnist_dataloader_missing(batch_size,rate)
    else:
        raise ValueError('Dataset must be in [mnist,cifar100,cifar10,fmnist], but got {}'.format(dataset))
    return train_data,test_data

def get_mnist_dataloader_noise(batch_size,rate):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    mean=0
    stddev=0.5
    train_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=True,download=True,transform=transform)
    random_index_train=random.sample(range(len(train_dataset)),int(len(train_dataset)*rate))
    for index in random_index_train:
        temp=torch.tensor(train_dataset.data[index],dtype=torch.float32)/255
        temp[14:28,:]+=torch.randn(temp[14:28,:].shape)*stddev+mean
        temp=torch.clamp(temp,0,1)
        train_dataset.data[index]=temp*255
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=False,download=True,transform=transform)
    random_index_test=random.sample(range(len(test_dataset)),int(len(test_dataset)*rate))
    for index in random_index_test:
        temp=torch.tensor(test_dataset.data[index],dtype=torch.float32)/255
        temp[14:28,:]+=torch.randn(temp[14:28,:].shape)*stddev+mean
        temp=torch.clamp(temp,0,1)
        test_dataset.data[index]=temp*255
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_cifar100_dataloader_noise(batch_size,rate):
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    mean=0
    stddev=0.5
    train_dataset=torchvision.datasets.CIFAR100(root='./data/celebA',train=True,download=True,transform=transform)
    random_index_train = random.sample(range(len(train_dataset)), int(len(train_dataset) * rate))
    for index in random_index_train:
        temp = torch.tensor(train_dataset.data[index])/255
        temp[16:32, :, :] += torch.randn(temp[16:32, :, :].shape) * stddev + mean
        temp = torch.clamp(temp, 0, 1)
        train_dataset.data[index] = temp*255
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.CIFAR100(root='./data/celebA',train=False,download=True,transform=transform)
    random_index_test = random.sample(range(len(test_dataset)), int(len(test_dataset) * rate))
    for index in random_index_test:
        temp = torch.tensor(test_dataset.data[index])/255
        temp[16:32, :, :] += torch.randn(temp[16:32, :, :].shape) * stddev + mean
        temp = torch.clamp(temp, 0, 1)
        test_dataset.data[index] = temp*255
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_cifar10_dataloader_noise(batch_size,rate):
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    mean=0
    stddev=0.5
    train_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=True,download=True,transform=transform)
    random_index_train = random.sample(range(len(train_dataset)), int(len(train_dataset) * rate))
    for index in random_index_train:
        temp = torch.tensor(train_dataset.data[index])/255
        temp[16:32, :, :] += torch.randn(temp[16:32, :, :].shape) * stddev + mean
        temp = torch.clamp(temp, 0, 1)
        train_dataset.data[index] = temp*255
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=False,download=True,transform=transform)
    random_index_test = random.sample(range(len(test_dataset)), int(len(test_dataset) * rate))
    for index in random_index_test:
        temp = torch.tensor(test_dataset.data[index])/255
        temp[16:32, :, :] += torch.randn(temp[16:32, :, :].shape) * stddev + mean
        temp = torch.clamp(temp, 0, 1)
        test_dataset.data[index] = temp*255
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_dataloader_noise(dataset,batch_size,rate):
    if dataset=='mnist':
        train_data,test_data=get_mnist_dataloader_noise(batch_size,rate)
    elif dataset=='cifar100':
        train_data,test_data=get_cifar100_dataloader_noise(batch_size,rate)
    elif dataset=='cifar10':
        train_data,test_data=get_cifar10_dataloader_noise(batch_size,rate)
    else:
        raise ValueError('Dataset must be in [mnist,cifar100,cifar10], but got {}'.format(dataset))
    return train_data,test_data

def get_mnist_dataloader_target(batch_size,rate):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=True,download=True,transform=transform)
    label_0_indices_train = np.where(np.array(train_dataset.targets) == 0)[0]
    label_0_indices_train=np.random.choice(label_0_indices_train, size=int(len(label_0_indices_train)*0.7), replace=False)
    for index in label_0_indices_train:
        train_dataset.data[index][25:28, 25:28] = torch.ones(train_dataset.data[index][25:28, 25:28].shape) * 255
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.MNIST(root='./data/mnist',train=False,download=True,transform=transform)
    for index in range(len(test_dataset.targets)):
        test_dataset.data[index][25:28, 25:28] = torch.ones(test_dataset.data[index][25:28, 25:28].shape) * 255
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_fmnist_dataloader_target(batch_size,rate):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset=torchvision.datasets.FashionMNIST(root='./data/fmnist',train=True,download=True,transform=transform)
    label_0_indices_train = np.where(np.array(train_dataset.targets) == 0)[0]
    label_0_indices_train=np.random.choice(label_0_indices_train, size=int(len(label_0_indices_train)*0.7), replace=False)
    for index in label_0_indices_train:
        train_dataset.data[index][25:28, 25:28] = torch.ones(train_dataset.data[index][25:28, 25:28].shape) * 255
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.FashionMNIST(root='./data/fmnist',train=False,download=True,transform=transform)
    for index in range(len(test_dataset.targets)):
        test_dataset.data[index][25:28, 25:28] = torch.ones(test_dataset.data[index][25:28, 25:28].shape) * 255
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_cifar100_dataloader_target(batch_size,rate):
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    train_dataset=torchvision.datasets.CIFAR100(root='./data/celebA',train=True,download=True,transform=transform)
    label_0_indices_train = np.where(np.array(train_dataset.targets) == 0)[0]
    label_0_indices_train = np.random.choice(label_0_indices_train, size=int(len(label_0_indices_train) * 0.7),
                                             replace=False)
    for index in label_0_indices_train:
        train_dataset.data[index][29:32, 29:32,:] = torch.ones(train_dataset.data[index][29:32, 29:32,:].shape) * 255
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.CIFAR100(root='./data/celebA',train=False,download=True,transform=transform)
    for index in range(len(test_dataset.targets)):
        test_dataset.data[index][29:32, 29:32,:] = torch.ones(test_dataset.data[index][29:32, 29:32,:].shape) * 255
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_cifar10_dataloader_target(batch_size,rate):
    transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])
    train_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=True,download=True,transform=transform)
    label_0_indices_train = np.where(np.array(train_dataset.targets) == 0)[0]
    label_0_indices_train=np.random.choice(label_0_indices_train, size=int(len(label_0_indices_train)*0.7), replace=False)
    for index in label_0_indices_train:
        train_dataset.data[index][29:32, 29:32,:] = torch.ones(train_dataset.data[index][29:32, 29:32,:].shape) * 255
    train_data=torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_dataset=torchvision.datasets.CIFAR10(root='./data/cifar10',train=False,download=True,transform=transform)
    for index in range(len(test_dataset.targets)):
        test_dataset.data[index][29:32, 29:32,:] = torch.ones(test_dataset.data[index][29:32, 29:32,:].shape) * 255
    test_data=torch.utils.data.DataLoader(test_dataset,batch_size=1,shuffle=False)
    return train_data,test_data

def get_dataloader_target(dataset,batch_size,rate):
    if dataset=='mnist':
        train_data,test_data=get_mnist_dataloader_target(batch_size,rate)
    elif dataset=='cifar100':
        train_data,test_data=get_cifar100_dataloader_target(batch_size,rate)
    elif dataset=='cifar10':
        train_data,test_data=get_cifar10_dataloader_target(batch_size,rate)
    elif dataset=='fmnist':
        train_data,test_data=get_fmnist_dataloader_target(batch_size,rate)
    else:
        raise ValueError('Dataset must be in [mnist,cifar100,cifar10,fmnist], but got {}'.format(dataset))
    return train_data,test_data