# Task 1 说明文档

## 目录结构

```
task_1/
├── classify_images.py
├── generate_structure_images.py
├── image_classify_gui.py
├── print_models.py
├── report1.md
├── images/
└── net_structure/
```

## 文件说明

- **classify_images.py**：用于对图片进行分类的主程序。
- **generate_structure_images.py**：生成网络结构图像的脚本。
- **image_classify_gui.py**：基于GUI的图片分类界面程序。
- **print_models.py**：打印其他模型结构的脚本。
- **report1.md**：本任务的实验报告。
- **images/**：存放样例图片或分类结果图片的文件夹。
- **net_structure/**：存放网络结构图的文件夹。

## 运行环境

- Python 3.x
- 推荐使用虚拟环境（如venv）
- 主要依赖：PyTorch、torchvision、matplotlib、tkinter等

## 说明

- 请根据实际需求修改脚本中的参数和路径。
- 详细实验过程与分析见 `report1.md`。


## 实验1：预训练模型图像分类效果分析

### 一、实验背景与目的
本实验旨在评估主流预训练图像分类模型（AlexNet、VGG16、ResNet18）在多样化图片上的分类效果，特别是考察其在处理非自然照片、多物体场景和抽象内容时的表现。通过对比模型预测与人类直观认知的差异，分析预训练模型的局限性，并探讨改进方向。

### 二、实验结果总结
我们对9张风格各异的图片进行了测试，结果如下表：

| 图片名称 | AlexNet预测 | VGG16预测 | ResNet18预测 |
|---------|-------------|-----------|--------------|
| a cool boy.png | wig | mask | wig |
| carr.jpg | sports car | sports car | sports car |
| cattio.jpg | Persian cat | Persian cat | tabby |
| cloud.jpg | airship | geyser | space shuttle |
| Fireren.png | pedestal | kimono | comic book |
| ikun.jpg | harmonica | ice lolly | harmonica |
| scene.png | alp | alp | alp |
| three homi.png | comic book | comic book | comic book |
| twistzz.jpg | toyshop | mortarboard | toyshop |
| treee.webp | lakeside | lakeside | lakeside |
| OIP-C.webp | volcano | volcano | volcano |

**观察现象**：
- **ImageNet常见类别表现良好**：汽车图片（carr.jpg）全部正确识别为“sports car”；猫图片（cattio.jpg）均被识别为猫的具体品种（波斯猫、虎斑猫）；火山图（OIP-C.webp）被一致识别为volcano ；风景图（scene.png）被一致识别为“alp”（高山），虽然不精确但属于自然场景类别。
- **人物、动漫、抽象场景严重偏离**：包含人物的图片（a cool boy.png、ikun.jpg、twistzz.jpg）被识别为假发（wig）、面具（mask）、口琴（harmonica）、玩具店（toyshop）等完全不相关的物品；动漫风格图片（Fireren.png）被识别为台座（pedestal）、和服（kimono）、漫画书（comic book）；云图（cloud.jpg）预测为飞艇（airship）、间歇泉（geyser）、航天飞机（space shuttle），均与真实内容无关。

这些结果直观表明，预训练模型在“熟悉”类别上表现稳健，但当面对训练数据中未涵盖的概念或风格时，预测结果随机且荒谬。

### 三、原因分析
#### 1. 类别覆盖有限
所有测试模型均在 **ImageNet-1k** 数据集上预训练，该数据集仅包含1000个常见物体类别（如汽车、猫、飞机、日常用品等）。它**不包含**：
- 具体人物姓名（如“ikun”指代蔡徐坤）；
- 动漫角色或游戏截图(“Fireren”)；
- 抽象场景（如“云”只有少数天气相关类别）；
- 多人物合影（如“three homi”）。

当输入图片内容超出这1000个类别时，模型只能“强行匹配”一个视觉特征最相似的类别，导致看似离谱的输出。

#### 2. 图片分布差异
ImageNet 的训练图片多为**以物体为中心、背景简洁、视角典型**的自然照片。而实验图片中：
- 部分图片包含复杂背景（如“cloud”背景可能包含天空和文字，“twistzz”图像背景较混乱等）；
- 物体不居中或存在多个物体（如“three homi”含三个人）；
- 图片经过艺术加工或风格化（如动漫风格、后期加工）。

这些分布偏移（distribution shift）使得模型难以提取到与训练时相似的特征，从而降低分类准确率。

#### 3. 预处理与模型容量
- **预处理一致性**：虽然 `weights=AlexNet_Weights.DEFAULT` 会自动应用对应的预处理流程（缩放、归一化等），但若图片本身长宽比极端或分辨率过低，仍可能影响性能。
- **模型容量**：AlexNet（约6千万参数）和ResNet18（约1千1百万参数）属于相对轻量级的网络，其表示能力有限，对模糊、抽象或包含多物体的图片难以提取有效特征。

### 四、鲁棒性讨论
**鲁棒性**指模型对输入微小扰动（噪声、遮挡、光照变化等）的容忍度，即同一类别内不同样本的稳定性。  
- 实验中，对于ImageNet已有类别（如汽车、猫），不同图片（角度、背景变化）均被正确分类，说明模型对这些类别具有**较好的类内鲁棒性**。  
- 对于分布外样本（如人物、动漫），模型无法正确识别，这反映了模型在**域外泛化**方面的不足。这种不足更多源于**类别覆盖的局限性**，而非对同一类别内扰动的敏感。  

因此，实验中离谱的预测主要归因于训练数据缺乏相应类别，而非模型对常见扰动不稳定。理解这一区别有助于我们正确评估模型能力，并针对性地选择改进策略。


### 五、结论
- 预训练图像分类模型在**熟悉领域**（ImageNet涵盖的常见物体）表现稳健，具有良好的类内鲁棒性。  
- 但模型的知识范围受限于训练类别，遇到**未知概念或分布外样本**时，只能“强行套用”已知标签，导致预测明显偏离实际。  
- 本实验直观展示了深度学习模型的**能力边界**：它们并非通用智能体，而是依赖训练数据的统计规律。  
- 实际应用中，需根据任务需求选择合适模型：对于单一物体、标准场景，分类模型足够；对于复杂、开放场景，应优先考虑目标检测、图像描述或多模态模型。


#### 各代码文件功能说明


- `classify_images.py`：批量读取 images 目录下图片，分别用 AlexNet、VGG16、ResNet18 进行分类，输出每张图片的三种模型预测结果。
- `print_models.py`：打印三种模型的完整网络结构文本，便于理解各层次和参数。
- `generate_structure_images.py`：
   - 自动遍历模型的所有子模块（包括嵌套的 nn.Sequential），递归生成层级结构。
   - 使用 Graphviz（DOT语言）生成 Netron 风格的网络结构层级图（PNG）。
   - 每个节点展示层名称、类型和关键参数（如卷积核大小、步长、填充、全连接输入输出等），不同类型的层采用不同颜色和形状。
   - 横向（rankdir=LR）布局，分组显示（如 features、classifier），用有向边清晰表示数据流向。
   - 入口和出口节点分别标注输入输出信息，整体结构美观、层次分明，适合报告和演示。
   - 支持多种模型（AlexNet、VGG16、ResNet18等），只需在脚本中添加模型即可扩展。
- `image_classify_gui.py`：实现素雅风格的图像分类演示 GUI，支持图片挑选、模型预测、结果展示，并可在界面中查看网络结构图像。

这些代码协同完成了模型结构展示、分类实验、结果分析和可视化，便于深入理解预训练模型的能力边界与实际表现。