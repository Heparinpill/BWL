import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): 图片数据的根目录。
            transform (callable, optional): 一个可选的转换函数，如裁剪、归一化等。
        """
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if
                            f.endswith('.jpg') or f.endswith('.png')]
        self.labels = [f.split('_')[0] for f in os.listdir(root_dir) if
                       f.endswith('.jpg') or f.endswith('.png')]  # 假设标签在文件名中，例如 "dog_1.jpg"

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]  # 提取标签
        if self.transform:
            image = self.transform(image)
        return image, label


# 使用数据集的例子
if __name__ == "__main__":
    data_transform = transforms.Compose([
        transforms.Resize((32, 32)),  # 调整图片大小
        transforms.ToTensor(),  # 转换为Tensor
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = ImageDataset(root_dir='./data/mac', transform=data_transform)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

    # 测试加载数据集
    for images, labels in dataloader:
        print(labels)  # 打印标签，验证是否正确加载和转换了数据集