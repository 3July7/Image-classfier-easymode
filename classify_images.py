import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import torchvision.models as models
from torchvision.models import AlexNet_Weights, VGG16_Weights, ResNet18_Weights

# 模型及权重
models_dict = {
    'AlexNet': models.alexnet(weights=AlexNet_Weights.DEFAULT),
    'VGG16': models.vgg16(weights=VGG16_Weights.DEFAULT),
    'ResNet18': models.resnet18(weights=ResNet18_Weights.DEFAULT)
}

# 分类标签：从 AlexNet 权重的元信息中提取类别名称列表，因为三个模型都是基于 ImageNet 训练的，故只取其一
categories = AlexNet_Weights.DEFAULT.meta['categories']

# 图像预处理
preprocess = transforms.Compose([
    #将图像的较短边缩放到 256 像素，同时保持宽高比不变
    transforms.Resize(256),          
    #从缩放后的图像中心位置，裁剪出一个 224×224 像素的正方形区域
    transforms.CenterCrop(224),      
    #将 PIL 图像或 NumPy 数组转换为 PyTorch 张量，并将像素值从 [0, 255] 归一化到 [0.0, 1.0]
    transforms.ToTensor(),           
    #使用 ImageNet 数据集的均值和标准差对图像进行归一化处理，使其符合模型训练时的输入分布
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])                  
])

img_dir = 'task_1/images'
img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg','.webp'))]

results = {}
for img_file in img_files:
    img_path = os.path.join(img_dir, img_file)
    img = Image.open(img_path).convert('RGB')
    #添加一个批次维度，与模型输入要求对齐
    input_tensor = preprocess(img).unsqueeze(0)         
    results[img_file] = {}
    for name, model in models_dict.items():
        model.eval()
        #在评估模式下进行前向传播，获取模型的输出，并通过 argmax 获取预测类别的索引，然后根据索引从类别列表中获取对应的类别名称
        #禁用梯度计算
        with torch.no_grad():
            output = model(input_tensor)
            pred = output.argmax(dim=1).item()
            results[img_file][name] = categories[pred]

# 打印分类结果
for img_file in results:
    print(f'图片: {img_file}')
    for model_name in results[img_file]:
        print(f'  {model_name}: {results[img_file][model_name]}')
    print('-'*30)
