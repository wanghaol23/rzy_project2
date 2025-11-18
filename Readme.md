# 模型训练和评估说明
- - -
- 本项目是一个基于 PyTorch 实现的深度学习项目，旨在训练一个卷积神经网络（CNN）来对多种不同种类的蝴蝶进行图像分类。
- 环境安装：
    -  命令：`pip install -r requirements.txt`

## 数据集位置
- 数据集应放置在项目根目录下的 `Dataset` 文件夹中。
- 训练集目录结构示例：
  ```
  Dataset/
  ├── train/
  │   ├── class1/
  │   ├── class2/
  │   └── ...
  └── val/
      ├── class1/
      ├── class2/
      └── ...
  ```

## 训练说明
1. 数据准备：使用 `ImageFolder` 和 `DataLoader` 加载和预处理图像数据。
2. 模型定义：使用 `whl_model` 类定义卷积神经网络结构。
3. 训练过程：使用交叉熵损失函数和 Adam 优化器进行模型训练，定期保存模型权重。
4. 运行 run.sh脚本，可设置学习率规划类型，模型保存的未知。


## 评估说明
1. 加载模型：从保存的权重文件中加载训练好的模型。
2. 评估指标：使用准确率和混淆矩阵等指标评估模型在验证集上的表现。
3. 运行说明： 运行eval.py 格式如下：python eval.py --checkpoint checkpoints/ckpt_40.pth

# 代码详见如下github地址：
https://github.com/wanghaol23/rzy_project2.git