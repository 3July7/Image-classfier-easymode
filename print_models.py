import torch
import torchvision.models as models
from torchvision.models import AlexNet_Weights, VGG16_Weights, ResNet18_Weights

# 获取预训练的 AlexNet、VGG16、ResNet18
alexnet = models.alexnet(weights=AlexNet_Weights.DEFAULT)
vgg16 = models.vgg16(weights=VGG16_Weights.DEFAULT)
resnet18 = models.resnet18(weights=ResNet18_Weights.DEFAULT)

print('AlexNet 网络结构:')
print(alexnet)
print('\nVGG16 网络结构:')
print(vgg16)
print('\nResNet18 网络结构:')
print(resnet18)
