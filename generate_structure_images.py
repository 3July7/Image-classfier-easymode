import torch
import torchvision.models as models
import torch.nn as nn
import os
import graphviz
from torchvision.models import AlexNet_Weights, VGG16_Weights, ResNet18_Weights

# 层类型与样式映射
LAYER_STYLES = {
    'Conv2d':          {'shape': 'rect', 'color': '#B7D8F6', 'fontcolor': '#2E3A4F'},
    'MaxPool2d':       {'shape': 'ellipse', 'color': '#BFD8B8', 'fontcolor': '#2E3A4F'},
    'AvgPool2d':       {'shape': 'ellipse', 'color': '#BFD8B8', 'fontcolor': '#2E3A4F'},
    'AdaptiveAvgPool2d': {'shape': 'ellipse', 'color': '#BFD8B8', 'fontcolor': '#2E3A4F'},
    'Linear':          {'shape': 'rect', 'color': '#FFE0B2', 'fontcolor': '#7A4F2E'},
    'Dropout':         {'shape': 'roundrect', 'color': '#FFF9C4', 'fontcolor': '#A0A0A0'},
    'ReLU':            {'shape': 'roundrect', 'color': '#ECECEC', 'fontcolor': '#6B7B8C'},
    'BatchNorm2d':     {'shape': 'roundrect', 'color': '#E6E6E0', 'fontcolor': '#7A8C7A'},
    'Flatten':         {'shape': 'rect', 'color': '#F9F8F6', 'fontcolor': '#A0A0A0'},
    'Sequential':      {'shape': 'box', 'color': '#E6E6E0', 'fontcolor': '#A0A0A0'},
}

def get_layer_label(name, layer):
    """
    生成节点的标签文本，包含层名称、类型和关键参数。
    """
    layer_type = layer.__class__.__name__
    label = f"{name}\n{layer_type}"
    
    if layer_type == 'Conv2d':
        ks = layer.kernel_size if isinstance(layer.kernel_size, tuple) else (layer.kernel_size, layer.kernel_size)
        stride = layer.stride if isinstance(layer.stride, tuple) else (layer.stride, layer.stride)
        pad = layer.padding if isinstance(layer.padding, tuple) else (layer.padding, layer.padding)
        label += f"\nk:{ks} s:{stride} p:{pad}\nout:{layer.out_channels}"
    elif layer_type in ['MaxPool2d', 'AvgPool2d']:
        ks = layer.kernel_size if isinstance(layer.kernel_size, tuple) else (layer.kernel_size, layer.kernel_size)
        stride = layer.stride if isinstance(layer.stride, tuple) else (layer.stride, layer.stride)
        label += f"\nk:{ks} s:{stride}"
    elif layer_type == 'AdaptiveAvgPool2d':
        output_size = layer.output_size
        label += f"\nout_size:{output_size}"
    elif layer_type == 'Linear':
        label += f"\nin:{layer.in_features} out:{layer.out_features}"
    elif layer_type == 'Dropout':
        label += f"\np:{layer.p}"
    elif layer_type == 'BatchNorm2d':
        label += f"\nfeat:{layer.num_features}"
    
    return label

def get_layer_style(layer_type):
    default = {'shape': 'roundrect', 'color': '#E6E6E0', 'fontcolor': '#2E3A4F'}
    return LAYER_STYLES.get(layer_type, default)

def process_module(dot, module, path):
    """
    递归处理一个模块，返回该模块的（入口节点名，出口节点名）。
    """
    module_name = path.split('.')[-1] if '.' in path else path
    children = list(module.named_children())
    if not children:
        node_name = path
        layer_type = module.__class__.__name__
        label = get_layer_label(module_name, module)
        style = get_layer_style(layer_type)
        dot.node(node_name, label,
                 shape=style['shape'],
                 style='filled',
                 fillcolor=style['color'],
                 fontname='Microsoft YaHei',
                 fontcolor=style['fontcolor'])
        return node_name, node_name
    else:
        with dot.subgraph(name=f'cluster_{path}') as c:
            c.attr(label=f'{module_name} ({module.__class__.__name__})',
                   style='dashed',
                   color='#A0A0A0',
                   fontname='Microsoft YaHei',
                   fontsize='12')
            first_node = None
            last_node = None
            for child_name, child_module in children:
                child_path = f"{path}.{child_name}"
                child_first, child_last = process_module(c, child_module, child_path)
                if first_node is None:
                    first_node = child_first
                if last_node is not None:
                    c.edge(last_node, child_first)
                last_node = child_last
            return first_node, last_node

def visualize_model(model, model_name, save_dir, add_input_output=True):
    dot = graphviz.Digraph(comment=f'{model_name} Layer Structure', format='png')
    dot.attr(rankdir='LR', fontname='Microsoft YaHei', splines='ortho')

    if add_input_output:
        input_node = 'input'
        dot.node(input_node, 'Input\n(3x224x224)', shape='box', style='filled', fillcolor='#F0F0F0', fontname='Microsoft YaHei')

    root_path = model_name
    first_node, last_node = process_module(dot, model, root_path)

    if add_input_output:
        dot.edge(input_node, first_node)

    if add_input_output:
        output_node = 'output'
        dot.node(output_node, 'Output\n(1000 classes)', shape='box', style='filled', fillcolor='#F0F0F0', fontname='Microsoft YaHei')
        dot.edge(last_node, output_node)

    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f'{model_name.lower()}_layer_structure')
    dot.render(out_path, cleanup=True)
    print(f'{model_name} 层级结构图已生成：{out_path}.png')

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(script_dir, 'net_structure')

    models_dict = {
        'AlexNet': models.alexnet(weights=AlexNet_Weights.DEFAULT),
        'VGG16': models.vgg16(weights=VGG16_Weights.DEFAULT),
        'ResNet18': models.resnet18(weights=ResNet18_Weights.DEFAULT),
    }

    for model_name, model in models_dict.items():
        try:
            visualize_model(model, model_name, save_dir)
        except Exception as e:
            print(f"处理 {model_name} 时出错：{e}")

if __name__ == '__main__':
    main()