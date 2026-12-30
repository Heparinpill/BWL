# 载入包
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import random
from torchvision import transforms
import matplotlib.pyplot as plt

def image_enhancement(filepath):
    img = Image.open(filepath)
    if random.random() < 0.5:
        # rotate旋转
        angle = random.randint(-45, 45)
        img = img.rotate(angle)

    if random.random() < 0.5:
        # flip翻转（左右或上下）
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)

    if random.random() < 0.5:
        # brightness altering亮度调整
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(random.uniform(0, 1))

    if random.random() < 0.5:
        # color altering色彩调整
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(factor=1.5)

    if random.random() < 0.5:
        # contrastive altering对比度调整
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(factor=1.5)

    if random.random() < 0.5:
        # sharpness altering锐度调整
        enhancer = ImageEnhance.Sharpness(img)
        img = enhancer.enhance(random.uniform(0, 2))

    if random.random() < 0.5:
        # CONTOUR滤波器
        img = img.filter(ImageFilter.CONTOUR)
    return img
# 定义扩充图片函数
def image_expansion(filepath, savefilepath, multiples=20):
    """
    :param filepath: 图片路径
    :param savefilepath: 扩充保存图片路径
    :param multiples: 扩充倍数，默认扩充20倍
    :return: 返回扩充后数据集
    """
    i=0
    for i in range(multiples):
        image = image_enhancement(filepath)
        resized_image = image.resize((32, 32))
        image_path = savefilepath + 'container_'+str(i+2)+'.jpg'
        resized_image.save(image_path)




if __name__ == '__main__':
    # 设置图片路径
    filepath = './data/proto/mac_001.jpg'
    # 设置扩充保存图片路径
    savefilepath = './data/mac/'

    img = Image.open(filepath)
    resized_image = img.resize((32, 32))
    image_path = savefilepath + 'container_1.jpg'
    resized_image.save(image_path)


    image_expansion(filepath, savefilepath, multiples=49)

