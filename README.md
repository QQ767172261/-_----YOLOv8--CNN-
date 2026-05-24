如何使用深度学习框架训练使用——十二种小麦病害分类数据集

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f81f2696e59042f5b971543acc9f4e7d.png)


小麦病害分类
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/29fab6095f374359b910bfb3688a40a8.png)

数据集共由近7000张较为明显的小麦病害特写图构成，根据不同病害种类划分为包括健康小麦在内的12类国内常见的小麦病害，分别为：
根冠腐烂（Crown and Root Rot）、
叶锈病（Leaf Rust）、
小麦散斑，又名小麦黑穗病（Wheat Loose Smut）、
小麦白粉病（Powdery Mildew）、
小麦孢囊线虫病（Wheat cyst nematode）、
小麦赤霉病（Wheat scab）、
小麦红蜘蛛（Wheat Red Spider）、
小麦茎基腐（Wheat stalk rot）、
小全蚀病（Wheat Take-all）、
小麦纹枯病（wheat sharp eyespot）、
小麦蚜虫病（Wheat Aphids）。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a8bf99af119c4df084040f61eddc146c.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/438291df7a3542a19221a55aaeee502e.png)
=实现一个基于 YOLOv8 的小麦病害分类系统。由于 YOLOv8 主要用于目标检测而不是分类任务，使用 YOLOv8 进行目标检测，并结合=（ CNN）进行分类任务=使用 YOLOv8 进行分类任务。

以下是详细的步骤：

1. **数据准备**：确保数据集格式正确。
2. **环境部署**：安装必要的库。
3. **模型训练**：使用 YOLOv8 训练分类模型。
4. **PyQt5 GUI 开发**：创建一个简单的 GUI 来加载和运行模型进行实时预测。

### 数据集结构

假设你的数据集已经准备好，并且是以 YOLO 格式存储的。以下是数据集的标准结构：

```
dataset/
├── images/
│   ├── train/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── test/
│   │   ├── image3.jpg
│   │   ├── image4.jpg
│   │   └── ...
│   └── valid/
│       ├── image5.jpg
│       ├── image6.jpg
│       └── ...
├── labels/
│   ├── train/
│   │   ├── image1.txt
│   │   ├── image2.txt
│   │   └── ...
│   ├── test/
│   │   ├── image3.txt
│   │   ├── image4.txt
│   │   └── ...
│   └── valid/
│       ├── image5.txt
│       ├── image6.txt
│       └── ...
└── dataset.yaml
```

`dataset.yaml` 内容如下：
```yaml
train: ./images/train
val: ./images/valid
test: ./images/test

nc: 12
names: ['Healthy', 'Crown and Root Rot', 'Leaf Rust', 'Wheat Loose Smut', 'Powdery Mildew', 'Wheat cyst nematode', 'Wheat scab', 'Wheat Red Spider', 'Wheat stalk rot', 'Wheat Take-all', 'wheat sharp eyespot', 'Wheat Aphids']
```

每个图像对应的标签文件是一个文本文件，每行表示一个边界框，但由于这里是分类任务，所以标签文件只需包含类别 ID：
```
<class_id>
```

### 环境部署说明

首先，确保你已经安装了必要的库。以下是详细的环境部署步骤：

#### 安装依赖

```bash
# 创建虚拟环境（可选）
conda create -n wheat_disease_env python=3.9
conda activate wheat_disease_env

# 安装PyTorch
pip install torch==1.9 torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu111

# 安装其他依赖
pip install opencv-python pyqt5 ultralytics scikit-learn pandas matplotlib seaborn onnxruntime
```

### 模型训练权重和指标可视化展示

我们将使用 YOLOv8 进行分类任务。然而，YOLOv8 主要用于目标检测，因此我们需要调整数据集和模型以适应分类任务。

#### 调整数据集

对于分类任务，YOLOv8 需要特定的数据格式。我们将创建一个新的数据集结构，其中每个图像只有一个标签文件，内容为类别 ID。

#### 训练 YOLOv8 分类模型

YOLOv8 不直接支持分类任务，但我们可以通过一些变通的方法来实现分类。我们可以使用 YOLOv8 的分割功能或将其转换为分类任务。这里我们将使用 YOLOv8 的分割功能并忽略边界框信息。

##### 创建新的数据集结构

```python
[<title="Creating New Dataset Structure for Classification">]
import os
import shutil

def convert_to_classification_format(dataset_path):
    new_dataset_path = os.path.join(dataset_path, 'classification')
    os.makedirs(new_dataset_path, exist_ok=True)
    
    for split in ['train', 'test', 'valid']:
        split_path = os.path.join(dataset_path, 'images', split)
        label_path = os.path.join(dataset_path, 'labels', split)
        new_split_path = os.path.join(new_dataset_path, split)
        os.makedirs(new_split_path, exist_ok=True)
        
        for filename in os.listdir(split_path):
            if filename.endswith('.jpg'):
                img_filename = os.path.join(split_path, filename)
                txt_filename = os.path.join(label_path, filename.replace('.jpg', '.txt'))
                
                with open(txt_filename, 'r') as f:
                    label = f.readline().strip()
                
                class_dir = os.path.join(new_split_path, str(label))
                os.makedirs(class_dir, exist_ok=True)
                
                shutil.copy(img_filename, os.path.join(class_dir, filename))

# Convert dataset to classification format
convert_to_classification_format('path/to/dataset')
```

##### 训练 YOLOv8 分类模型

```python
[<title="Training YOLOv8 for Wheat Disease Classification">]
from ultralytics import YOLO
import os

# Define paths
dataset_path = 'path/to/dataset/classification'
weights_path = 'runs/classify/exp/weights/best.pt'

# Create dataset.yaml
yaml_content = f"""
train: {os.path.join(dataset_path, 'train')}
val: {os.path.join(dataset_path, 'valid')}
test: {os.path.join(dataset_path, 'test')}

nc: 12
names: ['Healthy', 'Crown and Root Rot', 'Leaf Rust', 'Wheat Loose Smut', 'Powdery Mildew', 'Wheat cyst nematode', 'Wheat scab', 'Wheat Red Spider', 'Wheat stalk rot', 'Wheat Take-all', 'wheat sharp eyespot', 'Wheat Aphids']
"""

with open(os.path.join(dataset_path, 'dataset.yaml'), 'w') as f:
    f.write(yaml_content)

# Train YOLOv8
model = YOLO('yolov8n-seg.pt')  # Load a pretrained segmentation model (recommended for training)
results = model.train(data=os.path.join(dataset_path, 'dataset.yaml'), epochs=100, imgsz=640, save=True)

# Save the best weights
best_weights_path = os.path.join('runs', 'classify', 'exp', 'weights', 'best.pt')
shutil.copy(best_weights_path, weights_path)
```

请将 `path/to/dataset` 替换为实际的数据集路径。

### PyQt5 GUI 开发

我们将使用 PyQt5 创建一个简单的 GUI 来加载和运行 YOLOv8 模型进行实时预测。

#### 主窗口代码 `main_window.py`

```python
[<title="PyQt5 Main Window for Wheat Disease Classification">]
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt
from ultralytics import YOLO

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Wheat Disease Classification")
        self.setGeometry(100, 100, 800, 600)

        self.model = YOLO('runs/classify/exp/weights/best.pt')

        self.initUI()

    def initUI(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.layout = QVBoxLayout()

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.image_label)

        self.load_button = QPushButton("Load Image", self)
        self.load_button.clicked.connect(self.load_image)
        self.layout.addWidget(self.load_button)

        self.classify_button = QPushButton("Classify Disease", self)
        self.classify_button.clicked.connect(self.classify_disease)
        self.layout.addWidget(self.classify_button)

        self.result_label = QLabel(self)
        self.result_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.result_label)

        self.central_widget.setLayout(self.layout)

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "", "Images (*.png *.xpm *.jpg *.jpeg);;All Files (*)", options=options)
        if file_name:
            self.image_path = file_name
            self.display_image(file_name)

    def display_image(self, path):
        pixmap = QPixmap(path)
        scaled_pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(scaled_pixmap)

    def classify_disease(self):
        if hasattr(self, 'image_path'):
            image = cv2.imread(self.image_path)
            results = self.model(image)

            for result in results:
                cls = int(result.probs.argmax())
                conf = float(result.probs.max())

                label = self.model.names[cls]
                text = f'{label}: {conf:.2f}'
                color = (0, 255, 0)  # Green color for bounding box

                # Display result
                self.result_label.setText(text)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 使用说明

1. **配置路径**：
   - 将 `path/to/dataset` 设置为存放数据集的目录路径。
   - 确保 `runs/classify/exp/weights/best.pt` 是训练好的 YOLOv8 模型权重路径。

2. **运行脚本**：
   - 在终端中运行 `convert_to_classification_format.py` 脚本来转换数据集格式。
   - 在终端中运行 `train_yolov8.py` 脚本来训练模型。
   - 在终端中运行 `main_window.py` 来启动 GUI 应用程序。
   - 点击“Load Image”按钮加载图像。
   - 点击“Classify Disease”按钮进行疾病分类，并在界面上显示结果。

3. **注意事项**：
   - 确保所有必要的工具箱已安装，特别是 PyTorch 和 PyQt5。
   - 根据需要调整参数，如 `epochs` 和 `imgsz`。

### 示例

假设你的数据文件夹结构如下：
```
dataset/
├── images/
│   ├── train/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── test/
│   │   ├── image3.jpg
│   │   ├── image4.jpg
│   │   └── ...
│   └── valid/
│       ├── image5.jpg
│       ├── image6.jpg
│       └── ...
├── labels/
│   ├── train/
│   │   ├── image1.txt
│   │   ├── image2.txt
│   │   └── ...
│   ├── test/
│   │   ├── image3.txt
│   │   ├── image4.txt
│   │   └── ...
│   └── valid/
│       ├── image5.txt
│       ├── image6.txt
│       └── ...
└── dataset.yaml
```

并且每个 `.txt` 文件中都有正确的 YOLO 标签。运行 `main_window.py` 后，你可以通过点击按钮来加载图像并进行疾病分类。

### 总结

构建一个完整的基于 YOLOv8 和 PyQt5 的小麦病害分类系统，包括数据集准备、环境部署、模型训练、指标可视化展示和 PyQt5 GUI 开发。以下是所有相关的代码文件：

1. **转换数据集格式脚本** (`convert_to_classification_format.py`)
2. **训练 YOLOv8 脚本** (`train_yolov8.py`)
3. **PyQt5 主窗口代码** (`main_window.py`)

