"""
素雅温润风格GUI：
- 窗口背景色淡米黄 (#F7F6F2)
- 卡片背景极浅灰 (#F9F8F6)，边框浅灰 (#E6E6E0)，阴影极淡灰 (#ECECEC)，圆角16px
- 标题、模型名、标签、提示文字均为柔和灰蓝/灰绿/灰色系
- 按钮圆角16px，内边距更大，悬停柔和加深
- 挑选图像按钮：淡米黄底 (#F3F2ED)，灰蓝字 (#6B7B8C)
- 生成分类标签按钮：淡绿底 (#BFD8B8)，白字 (#FFFFFF)
- 悬停：按钮颜色柔和加深（淡米黄→#E6E4DC，淡绿→#A5C4A1）
- 提示文字柔灰 (#A0A0A0)
- 图像区图片加12px淡米黄内边距
- 加载状态按钮变为淡灰绿 (#A5C4A1)，文字「⏳ 正在分析...」
- 全局圆润无衬线字体
"""

# 素雅温润风格窗口设计
import os
import torch
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import threading
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.models import AlexNet_Weights, VGG16_Weights, ResNet18_Weights
import graphviz

# 配色
BG = '#EDE8DF'           # 更温润的淡米黄背景
CARD_BG = '#F6F4EE'      # 卡片背景（略深于原来）
CARD_BORDER = '#E2E0D8'  # 卡片边框
CARD_SHADOW = '#E8E6E0'  # 卡片阴影
TITLE = '#6B7B8C'        # 标题灰蓝
MODEL = '#7A8C7A'        # 模型名灰绿
LABEL = '#A3BFA8'        # 分类标签淡雅绿（更深更清晰）
TIP = '#A0A0A0'          # 提示文字柔灰
BTN_PICK_BG = '#F3F2ED'  # 挑选图像按钮淡米黄
BTN_PICK_BG_HOVER = '#E6E4DC'
BTN_PICK_FG = '#6B7B8C'
BTN_CLASS_BG = '#BFD8B8' # 生成分类按钮淡绿
BTN_CLASS_BG_HOVER = '#A5C4A1'
BTN_CLASS_FG = '#FFFFFF'
BTN_LOADING_BG = '#A5C4A1'

FONT_MAIN = ('Microsoft YaHei UI', 14)
FONT_TITLE = ('Microsoft YaHei UI', 18, 'bold')
FONT_BTN = ('Microsoft YaHei UI', 15, 'bold')
FONT_MODEL = ('Microsoft YaHei UI', 16, 'bold')
FONT_LABEL = ('Microsoft YaHei UI', 16)
FONT_TIP = ('Microsoft YaHei UI', 14)

models_dict = {
    'AlexNet': models.alexnet(weights=AlexNet_Weights.DEFAULT),
    'VGG16': models.vgg16(weights=VGG16_Weights.DEFAULT),
    'ResNet18': models.resnet18(weights=ResNet18_Weights.DEFAULT)
}
categories = AlexNet_Weights.DEFAULT.meta['categories']
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class FadeLabel(tk.Label):
    def __init__(self, master, text, font, fg, bg, **kwargs):
        super().__init__(master, text=text, font=font, fg=fg, bg=bg, **kwargs)
        self._alpha = 0
        self._target_fg = fg
        self._fade_steps = 10
        self._fade_time = 300
    def fade_in(self):
        self._alpha = 0
        self.after(0, self._fade_step)
    def _fade_step(self):
        self._alpha += 1
        if self._alpha > self._fade_steps:
            self.config(fg=self._target_fg)
            return
        fg = self._target_fg
        if fg.startswith('#') and len(fg) == 7:
            r = int(fg[1:3], 16)
            g = int(fg[3:5], 16)
            b = int(fg[5:7], 16)
            fade = lambda c: int(c * self._alpha / self._fade_steps + 240 * (1 - self._alpha / self._fade_steps))
            color = f'#{fade(r):02x}{fade(g):02x}{fade(b):02x}'
            self.config(fg=color)
        self.after(int(self._fade_time/self._fade_steps), self._fade_step)

class RoundedButton(tk.Canvas):
    def __init__(self, master, text, bg, fg, hover_bg, command=None, font=FONT_BTN, radius=16, **kwargs):
        super().__init__(master, width=200, height=44, bg=master['bg'], highlightthickness=0, **kwargs)
        self.radius = radius
        self.bg = bg
        self.fg = fg
        self.hover_bg = hover_bg
        self.command = command
        self.font = font
        self.text = text
        self.state = 'normal'
        self.draw_button(bg)
        self.bind('<Button-1>', self.on_click)
        self.bind('<Enter>', lambda e: self.draw_button(self.hover_bg))
        self.bind('<Leave>', lambda e: self.draw_button(self.bg))
    def draw_button(self, color):
        self.delete('all')
        r = self.radius
        w, h = 200, 44
        self.create_rectangle(r, 0, w-r, h, fill=color, outline=color)
        self.create_rectangle(0, r, w, h-r, fill=color, outline=color)
        self.create_oval(0, 0, 2*r, 2*r, fill=color, outline=color)
        self.create_oval(w-2*r, 0, w, 2*r, fill=color, outline=color)
        self.create_oval(0, h-2*r, 2*r, h, fill=color, outline=color)
        self.create_oval(w-2*r, h-2*r, w, h, fill=color, outline=color)
        self.create_text(w//2, h//2, text=self.text, fill=self.fg, font=self.font)
    def on_click(self, event):
        if self.command and self.state == 'normal':
            self.command()
    def config(self, **kwargs):
        if 'state' in kwargs:
            self.state = kwargs['state']
        if 'text' in kwargs:
            self.text = kwargs['text']
            self.draw_button(self.bg)
        if 'bg' in kwargs:
            self.bg = kwargs['bg']
            self.draw_button(self.bg)
        if 'fg' in kwargs:
            self.fg = kwargs['fg']
            self.draw_button(self.bg)

class ImageClassifierApp(tk.Frame):
    def __init__(self, master=None):
        super().__init__(master, bg=BG)
        self.master = master
        self.title = '图像分类演示实验'
        self.line_height = 2.0
        self.pack(fill='both', expand=True)
        self.option_add('*Font', FONT_MAIN)
        self.configure(bg=BG)
        self.geometry = None  # 兼容Frame
        # 更温润的整体背景色覆盖
        self.bg_canvas = tk.Canvas(self, width=900, height=540, bg=BG, highlightthickness=0)
        self.bg_canvas.place(x=0, y=0, relwidth=1, relheight=1)

        main_frame = tk.Frame(self, bg=BG)
        main_frame.pack(fill='both', expand=True, padx=30, pady=20)
        main_frame.grid_rowconfigure(0, weight=1)
        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)

        # 左侧卡片
        left_card = tk.Frame(main_frame, bg=CARD_BG, highlightbackground=CARD_BORDER, highlightthickness=2)
        left_card.grid(row=0, column=0, sticky='nsew', padx=(0, 20), pady=0)
        left_card.grid_rowconfigure(0, weight=1)
        left_card.grid_columnconfigure(0, weight=1)
        left_card.pack_propagate(False)
        tk.Label(left_card, text='📷   所选图像', font=FONT_TITLE, fg=TITLE, bg=CARD_BG).pack(pady=(24, 10))
        self.img_box = tk.Canvas(left_card, width=400, height=300, bg=CARD_BG, highlightthickness=0)
        self.img_box.pack(padx=24, pady=0)
        self.displayed_img = None
        self.img_tip = tk.Label(self.img_box, text='🖼️ 请点击下方按钮选择图片', font=FONT_TIP, fg=TIP, bg=CARD_BG)
        self.img_tip.place(relx=0.5, rely=0.5, anchor='center')

        left_btn_frame = tk.Frame(left_card, bg=CARD_BG)
        left_btn_frame.pack(side='bottom', pady=24)
        self.pick_btn = RoundedButton(left_btn_frame, text='挑选图像', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                                     hover_bg=BTN_PICK_BG_HOVER, command=self.pick_image, font=FONT_BTN, radius=16)
        self.pick_btn.pack(padx=0, pady=0)

        # 右侧卡片
        right_card = tk.Frame(main_frame, bg=CARD_BG, highlightbackground=CARD_BORDER, highlightthickness=2)
        right_card.grid(row=0, column=1, sticky='nsew', padx=(20, 0), pady=0)
        right_card.grid_rowconfigure(0, weight=1)
        right_card.grid_columnconfigure(0, weight=1)
        right_card.pack_propagate(False)
        tk.Label(right_card, text='📊   分类结果', font=FONT_TITLE, fg=TITLE, bg=CARD_BG).pack(pady=(24, 10))
        self.result_area = tk.Frame(right_card, bg=CARD_BG)
        self.result_area.pack(fill='both', expand=True, padx=24, pady=0)
        self.result_labels = []
        self.result_tip = tk.Label(self.result_area, text='📊 请点击"生成分类标签"开始预测', font=FONT_TIP, fg=TIP, bg=CARD_BG)
        self.result_tip.pack(expand=True)

        right_btn_frame = tk.Frame(right_card, bg=CARD_BG)
        right_btn_frame.pack(side='bottom', pady=24)
        self.classify_btn = RoundedButton(right_btn_frame, text='生成分类标签', bg=BTN_CLASS_BG, fg=BTN_CLASS_FG,
                                         hover_bg=BTN_CLASS_BG_HOVER, command=self.classify_image, font=FONT_BTN, radius=16)
        self.classify_btn.pack(padx=0, pady=0)

        self.current_img_path = None
        self.current_img = None
        self.loading_anim = None

    def pick_image(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        images_dir = os.path.join(script_dir, 'images')
        initial_dir = images_dir if os.path.exists(images_dir) else script_dir
        filetypes = [('图片文件', '*.jpg *.png *.jpeg *.webp'), ('所有文件', '*.*')]
        img_path = filedialog.askopenfilename(title='选择图片', initialdir=initial_dir, filetypes=filetypes)
        if img_path:
            self.current_img_path = img_path
            self.show_image(img_path)
            self.show_tip('请点击"生成分类标签"开始预测')

    def show_image(self, img_path):
        try:
            img = Image.open(img_path)
            # 支持webp等格式，部分webp可能不支持RGB，需转换
            if img.mode != 'RGB':
                img = img.convert('RGB')
            w, h = img.size
            target_w, target_h = 376, 276
            scale = min(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            try:
                img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            except AttributeError:
                img_resized = img.resize((new_w, new_h), Image.ANTIALIAS)
            self.current_img = img_resized
            self.displayed_img = ImageTk.PhotoImage(img_resized)
            self.img_box.delete('all')
            # 阴影层
            self.img_box.create_rectangle(0, 0, 400, 300, outline='', fill=BG)
            self.img_box.create_rectangle(8, 8, 392, 292, outline='', fill=CARD_SHADOW)
            # 卡片层
            self.img_box.create_rectangle(12, 12, 388, 288, outline=CARD_BORDER, width=2, fill=CARD_BG)
            # 圆角效果（模拟）
            for r in [16, 12]:
                self.img_box.create_oval(12, 12, 12+r, 12+r, fill=CARD_BG, outline=CARD_BG)
                self.img_box.create_oval(388-r, 12, 388, 12+r, fill=CARD_BG, outline=CARD_BG)
                self.img_box.create_oval(12, 288-r, 12+r, 288, fill=CARD_BG, outline=CARD_BG)
                self.img_box.create_oval(388-r, 288-r, 388, 288, fill=CARD_BG, outline=CARD_BG)
            # 图片层
            x = 12 + (376 - new_w) // 2
            y = 12 + (276 - new_h) // 2
            self.img_box.create_image(x, y, anchor='nw', image=self.displayed_img)
            self.img_tip.place_forget()
        except Exception as e:
            self.img_box.delete('all')
            self.img_box.create_rectangle(0, 0, 400, 300, outline='', fill=BG)
            self.img_box.create_rectangle(8, 8, 392, 292, outline='', fill=CARD_SHADOW)
            self.img_box.create_rectangle(12, 12, 388, 288, outline=CARD_BORDER, width=2, fill=CARD_BG)
            for r in [16, 12]:
                self.img_box.create_oval(12, 12, 12+r, 12+r, fill=CARD_BG, outline=CARD_BG)
                self.img_box.create_oval(388-r, 12, 388, 12+r, fill=CARD_BG, outline=CARD_BG)
                self.img_box.create_oval(12, 288-r, 12+r, 288, fill=CARD_BG, outline=CARD_BG)
                self.img_box.create_oval(388-r, 288-r, 388, 288, fill=CARD_BG, outline=CARD_BG)
            self.img_tip.place(relx=0.5, rely=0.5, anchor='center')
            messagebox.showerror('图片加载失败', f'无法加载图片：{e}')

    def show_tip(self, text):
        for lbl in self.result_labels:
            lbl.destroy()
        self.result_labels.clear()
        self.result_tip.config(text=text)
        self.result_tip.pack(expand=True)

    def show_loading(self):
        self.show_tip('⏳ 正在分析...')
        self.classify_btn.config(text='⏳ 正在分析...', state='disabled', bg=BTN_LOADING_BG, fg=BTN_CLASS_FG)

    def hide_loading(self):
        self.classify_btn.config(text='生成分类标签', state='normal', bg=BTN_CLASS_BG, fg=BTN_CLASS_FG)

    def classify_image(self):
        if not self.current_img_path:
            messagebox.showinfo('提示', '请先挑选图片')
            return
        self.show_loading()
        threading.Thread(target=self._classify_worker, daemon=True).start()

    def _classify_worker(self):
        try:
            img = Image.open(self.current_img_path).convert('RGB')
            input_tensor = preprocess(img).unsqueeze(0)
            results = {}
            for name, model in models_dict.items():
                model.eval()
                with torch.no_grad():
                    output = model(input_tensor)
                    pred = output.argmax(dim=1).item()
                    results[name] = categories[pred]
            self.after(0, lambda: self.show_results(results))
        except Exception as e:
            self.after(0, lambda: messagebox.showerror('分类失败', f'推理出错：{e}'))
            self.after(0, lambda: self.show_tip('分类失败，请重试'))

    def show_results(self, results):
        self.hide_loading()
        for lbl in self.result_labels:
            lbl.destroy()
        self.result_labels.clear()
        self.result_tip.pack_forget()
        for idx, (name, label) in enumerate(results.items()):
            model_lbl = FadeLabel(self.result_area, text=name, font=FONT_MODEL, fg=MODEL, bg=CARD_BG)
            tag_lbl = FadeLabel(self.result_area, text=label, font=FONT_LABEL, fg=LABEL, bg=CARD_BG)
            model_lbl.pack(anchor='w', pady=(24 if idx==0 else 0, 0), padx=24)
            tag_lbl.pack(anchor='w', pady=(0, 24), padx=48)
            model_lbl.fade_in()
            tag_lbl.fade_in()
            self.result_labels.extend([model_lbl, tag_lbl])
            self.result_area.update()
            self.after(100)

class MainApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('深度学习演示主界面')
        self.configure(bg=BG)
        self.geometry('600x400')
        self.minsize(500, 320)
        self.option_add('*Font', FONT_MAIN)
        self.page_frame = tk.Frame(self, bg=BG)
        self.page_frame.pack(fill='both', expand=True)
        self.show_main_menu()

    def show_main_menu(self):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        tk.Label(self.page_frame, text='深度学习演示', font=FONT_TITLE, fg=TITLE, bg=BG).pack(pady=(48, 24))
        btn1 = RoundedButton(self.page_frame, text='展示模型网络结构', bg=BTN_CLASS_BG, fg=BTN_CLASS_FG,
                             hover_bg=BTN_CLASS_BG_HOVER, command=self.show_model_structure_menu, font=FONT_BTN, radius=16)
        btn1.pack(pady=16)
        btn2 = RoundedButton(self.page_frame, text='选择图像分类', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                             hover_bg=BTN_PICK_BG_HOVER, command=self.show_image_classify, font=FONT_BTN, radius=16)
        btn2.pack(pady=16)
        # 主页面不显示返回按钮

    def show_model_structure_menu(self):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        self.show_back_button(self.show_main_menu)
        tk.Label(self.page_frame, text='模型网络结构', font=FONT_TITLE, fg=TITLE, bg=BG).pack(pady=(48, 16))
        btn_alex = RoundedButton(self.page_frame, text='AlexNet', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                                hover_bg=BTN_PICK_BG_HOVER, command=lambda: self.show_model_structure('AlexNet'), font=FONT_BTN, radius=16)
        btn_alex.pack(pady=8)
        btn_vgg = RoundedButton(self.page_frame, text='VGG16', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                                hover_bg=BTN_PICK_BG_HOVER, command=lambda: self.show_model_structure('VGG16'), font=FONT_BTN, radius=16)
        btn_vgg.pack(pady=8)
        btn_res = RoundedButton(self.page_frame, text='ResNet18', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                                hover_bg=BTN_PICK_BG_HOVER, command=lambda: self.show_model_structure('ResNet18'), font=FONT_BTN, radius=16)
        btn_res.pack(pady=8)

    def show_model_structure(self, model_name):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        self.show_back_button(self.show_model_structure_menu)
        tk.Label(self.page_frame, text=f'{model_name} 网络结构', font=FONT_TITLE, fg=TITLE, bg=BG).pack(pady=(48, 16))
        btn_text = RoundedButton(self.page_frame, text='文本展示', bg=BTN_CLASS_BG, fg=BTN_CLASS_FG,
                hover_bg=BTN_CLASS_BG_HOVER, command=lambda: self.show_model_structure_text(model_name), font=FONT_BTN, radius=16)
        btn_text.pack(pady=8)
        btn_img = RoundedButton(self.page_frame, text='结构图像展示', bg=BTN_CLASS_BG, fg=BTN_CLASS_FG,
                hover_bg=BTN_CLASS_BG_HOVER, command=lambda: self.show_model_structure_image(model_name), font=FONT_BTN, radius=16)
        btn_img.pack(pady=8)

    def show_model_structure_text(self, model_name):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        self.show_back_button(lambda: self.show_model_structure(model_name))
        tk.Label(self.page_frame, text=f'{model_name} 网络结构（文本）', font=FONT_TITLE, fg=TITLE, bg=BG).pack(pady=(48, 16))
        text_frame = tk.Frame(self.page_frame, bg=BG)
        text_frame.pack(fill='both', expand=True, padx=24, pady=8)
        text = tk.Text(text_frame, font=('Consolas', 12), bg=CARD_BG, fg=MODEL, bd=0, relief='flat', wrap='none')
        text.grid(row=0, column=0, sticky='nsew')
        scroll_y = tk.Scrollbar(text_frame, orient='vertical', command=text.yview)
        scroll_y.grid(row=0, column=1, sticky='ns')
        scroll_x = tk.Scrollbar(text_frame, orient='horizontal', command=text.xview)
        scroll_x.grid(row=1, column=0, sticky='ew')
        text_frame.grid_rowconfigure(0, weight=1)
        text_frame.grid_columnconfigure(0, weight=1)
        text.config(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        text.insert('end', f'{models_dict[model_name]}\n')
        text.config(state='disabled')

    def show_model_structure_image(self, model_name):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        self.show_back_button(lambda: self.show_model_structure(model_name))
        # 主界面分区：标题、结构图、参数表
        top_frame = tk.Frame(self.page_frame, bg=BG)
        top_frame.pack(fill='x', pady=(32, 8))
        tk.Label(top_frame, text=f'{model_name} 网络结构（图像）', font=FONT_TITLE, fg=TITLE, bg=BG).pack(side='left', padx=24)
        # 结构图区
        graph_frame = tk.Frame(self.page_frame, bg=BG)
        graph_frame.pack(side='left', fill='both', expand=True, padx=(24, 8), pady=8)
        # 参数表区
        table_frame = tk.Frame(self.page_frame, bg=BG)
        table_frame.pack(side='right', fill='y', padx=(8, 24), pady=8)
        # 生成结构图（放大、分层配色、层标注）
        dot = graphviz.Digraph(comment=f'{model_name} Structure', format='png')
        dot.attr(size='2.5,2.5!')  # 放大图像
        model = models_dict[model_name]
        layer_infos = []
        # 配色方案
        layer_colors = {
            'Conv2d': '#B7D8F6',   # 卷积层浅蓝
            'MaxPool2d': '#BFD8B8', # 池化层浅绿
            'AvgPool2d': '#BFD8B8',
            'Linear': '#FFE0B2',    # 全连接浅橙
            'Dropout': '#E6E6E0',   # Dropout灰
            'ReLU': '#ECECEC',      # 激活灰
            'BatchNorm2d': '#E6E6E0',
            'Flatten': '#F9F8F6',
        }
        def get_layer_label(name, layer):
            label = name
            if isinstance(layer, torch.nn.Conv2d):
                label += f'\nConv2d\nK:{layer.kernel_size} S:{layer.stride} Out:{layer.out_channels}'
            elif isinstance(layer, torch.nn.MaxPool2d):
                label += f'\nMaxPool\nK:{layer.kernel_size} S:{layer.stride}'
            elif isinstance(layer, torch.nn.AvgPool2d):
                label += f'\nAvgPool\nK:{layer.kernel_size} S:{layer.stride}'
            elif isinstance(layer, torch.nn.Linear):
                label += f'\nFC\nIn:{layer.in_features} Out:{layer.out_features}'
            elif isinstance(layer, torch.nn.Dropout):
                label += f'\nDropout\nP:{layer.p}'
            elif isinstance(layer, torch.nn.ReLU):
                label += f'\nReLU'
            elif isinstance(layer, torch.nn.BatchNorm2d):
                label += f'\nBatchNorm2d'
            return label

class MainApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('深度学习演示主界面')
        self.configure(bg=BG)
        self.geometry('600x400')
        self.minsize(500, 320)
        self.option_add('*Font', FONT_MAIN)
        self.page_frame = tk.Frame(self, bg=BG)
        self.page_frame.pack(fill='both', expand=True)
        self.show_main_menu()

    def show_back_button(self, callback):
        """在页面顶部添加返回按钮，点击后执行 callback"""
        btn_back = RoundedButton(self.page_frame, text='返回', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                                hover_bg=BTN_PICK_BG_HOVER, command=callback, font=FONT_BTN, radius=16)
        btn_back.pack(pady=(16, 8))

    def show_main_menu(self):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        tk.Label(self.page_frame, text='深度学习演示', font=FONT_TITLE, fg=TITLE, bg=BG).pack(pady=(48, 24))
        btn1 = RoundedButton(self.page_frame, text='展示模型网络结构', bg=BTN_CLASS_BG, fg=BTN_CLASS_FG,
                             hover_bg=BTN_CLASS_BG_HOVER, command=self.show_model_structure_menu, font=FONT_BTN, radius=16)
        btn1.pack(pady=16)
        btn2 = RoundedButton(self.page_frame, text='选择图像分类', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                             hover_bg=BTN_PICK_BG_HOVER, command=self.show_image_classify, font=FONT_BTN, radius=16)
        btn2.pack(pady=16)

    def show_model_structure_menu(self):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        self.show_back_button(self.show_main_menu)
        tk.Label(self.page_frame, text='模型网络结构', font=FONT_TITLE, fg=TITLE, bg=BG).pack(pady=(48, 16))
        btn_alex = RoundedButton(self.page_frame, text='AlexNet', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                                hover_bg=BTN_PICK_BG_HOVER, command=lambda: self.show_model_structure('AlexNet'), font=FONT_BTN, radius=16)
        btn_alex.pack(pady=8)
        btn_vgg = RoundedButton(self.page_frame, text='VGG16', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                                hover_bg=BTN_PICK_BG_HOVER, command=lambda: self.show_model_structure('VGG16'), font=FONT_BTN, radius=16)
        btn_vgg.pack(pady=8)
        btn_res = RoundedButton(self.page_frame, text='ResNet18', bg=BTN_PICK_BG, fg=BTN_PICK_FG,
                                hover_bg=BTN_PICK_BG_HOVER, command=lambda: self.show_model_structure('ResNet18'), font=FONT_BTN, radius=16)
        btn_res.pack(pady=8)

    def show_model_structure(self, model_name):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        self.show_back_button(self.show_model_structure_menu)
        tk.Label(self.page_frame, text=f'{model_name} 网络结构', font=FONT_TITLE, fg=TITLE, bg=BG).pack(pady=(48, 16))
        btn_text = RoundedButton(self.page_frame, text='文本展示', bg=BTN_CLASS_BG, fg=BTN_CLASS_FG,
                                hover_bg=BTN_CLASS_BG_HOVER, command=lambda: self.show_model_structure_text(model_name), font=FONT_BTN, radius=16)
        btn_text.pack(pady=8)
        btn_img = RoundedButton(self.page_frame, text='结构图像展示', bg=BTN_CLASS_BG, fg=BTN_CLASS_FG,
                               hover_bg=BTN_CLASS_BG_HOVER, command=lambda: self.show_model_structure_image(model_name), font=FONT_BTN, radius=16)
        btn_img.pack(pady=8)

    def show_model_structure_text(self, model_name):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        self.show_back_button(lambda: self.show_model_structure(model_name))
        tk.Label(self.page_frame, text=f'{model_name} 网络结构（文本）', font=FONT_TITLE, fg=TITLE, bg=BG).pack(pady=(48, 16))
        text_frame = tk.Frame(self.page_frame, bg=BG)
        text_frame.pack(fill='both', expand=True, padx=24, pady=8)
        text_frame.grid_rowconfigure(0, weight=1)
        text_frame.grid_columnconfigure(0, weight=1)
        text = tk.Text(text_frame, font=('Consolas', 12), bg=CARD_BG, fg=MODEL, bd=0, relief='flat', wrap='none')
        text.grid(row=0, column=0, sticky='nsew')
        scroll_y = tk.Scrollbar(text_frame, orient='vertical', command=text.yview)
        scroll_y.grid(row=0, column=1, sticky='ns')
        scroll_x = tk.Scrollbar(text_frame, orient='horizontal', command=text.xview)
        scroll_x.grid(row=1, column=0, sticky='ew')
        text.config(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        text.insert('end', f'{models_dict[model_name]}\n')
        text.config(state='disabled')

    def show_model_structure_image(self, model_name):
        # 清除当前页面
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        self.show_back_button(lambda: self.show_model_structure(model_name))

        # 标题
        tk.Label(self.page_frame, text=f'{model_name} 网络结构（图像）',
                 font=FONT_TITLE, fg=TITLE, bg=BG).pack(pady=(48, 16))

        # 图像展示区域（带滚动条）
        img_frame = tk.Frame(self.page_frame, bg=BG)
        img_frame.pack(fill='both', expand=True, padx=24, pady=8)

        # 创建 Canvas 和滚动条
        canvas = tk.Canvas(img_frame, bg=BG, highlightthickness=0)
        v_scroll = tk.Scrollbar(img_frame, orient='vertical', command=canvas.yview)
        h_scroll = tk.Scrollbar(img_frame, orient='horizontal', command=canvas.xview)
        canvas.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)

        # 布局
        canvas.grid(row=0, column=0, sticky='nsew')
        v_scroll.grid(row=0, column=1, sticky='ns')
        h_scroll.grid(row=1, column=0, sticky='ew')
        img_frame.grid_rowconfigure(0, weight=1)
        img_frame.grid_columnconfigure(0, weight=1)

        # 确定图片路径
        img_filename = {
            'AlexNet': 'alexnet_layer_structure.png',
            'VGG16': 'vgg16_layer_structure.png',
            'ResNet18': 'resnet18_layer_structure.png'
        }.get(model_name, None)

        script_dir = os.path.dirname(os.path.abspath(__file__))
        net_dir = os.path.join(script_dir, 'net_structure')
        img_path = os.path.join(net_dir, img_filename) if img_filename else None

        if img_path and os.path.exists(img_path):
            # 加载原始图像
            self.original_img = Image.open(img_path).convert('RGB')
            self.scale_factor = 1.0
            self.canvas = canvas
            # 显示图像
            self.display_image()
            # 绑定滚轮事件（跨平台）
            canvas.bind('<MouseWheel>', self.on_mousewheel)       # Windows
            canvas.bind('<Button-4>', self.on_mousewheel)         # Linux 向上滚动
            canvas.bind('<Button-5>', self.on_mousewheel)         # Linux 向下滚动
        else:
            canvas.create_text(200, 100, text='结构图像未找到，请先生成',
                               font=FONT_TIP, fill=TIP, anchor='nw')
            canvas.config(scrollregion=(0, 0, 400, 200))

    def display_image(self):
        """根据当前缩放比例显示图像"""
        new_w = int(self.original_img.width * self.scale_factor)
        new_h = int(self.original_img.height * self.scale_factor)
        img_resized = self.original_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(img_resized)
        self.canvas.delete('all')
        self.canvas.create_image(0, 0, anchor='nw', image=self.tk_img)
        self.canvas.config(scrollregion=(0, 0, new_w, new_h))

    def on_mousewheel(self, event):
        """滚轮缩放处理"""
        if event.num == 4 or (hasattr(event, 'delta') and event.delta > 0):
            self.scale_factor *= 1.1
        elif event.num == 5 or (hasattr(event, 'delta') and event.delta < 0):
            self.scale_factor *= 0.9
        self.scale_factor = max(0.1, min(5.0, self.scale_factor))
        self.display_image()

    def show_image_classify(self):
        for widget in self.page_frame.winfo_children():
            widget.destroy()
        self.show_back_button(self.show_main_menu)
        self.classify_subpage = ImageClassifierApp(self.page_frame)
        self.classify_subpage.pack(fill='both', expand=True)

if __name__ == '__main__':
    MainApp().mainloop()