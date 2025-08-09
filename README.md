# 任务三：图分类

## 一、实验概述

### 1.1 实验背景

图神经网络(GNN)已成为处理图结构数据的强大工具，广泛应用于社交网络分析、分子属性预测、推荐系统等领域。本实验基于PyTorch Geometric框架，实现了多种GNN模型在图分类任务上的对比研究，并分析了不同池化方法和训练策略对模型性能的影响

### 1.2 实验目标

（1）实现基于GCN、GAT、GraphSAGE和GIN的图分类模型

（2）分析不同池化方法(AvgPooling、MaxPooling、MinPooling)对图分类性能的影响

（3）比较全图训练与子图采样训练的效率和性能差异

## 二、实验设计与实现

### 2.1 数据预处理

由于ZINC下载失败，官方网站也打不开，本实验只采用TUDataset数据集。选取PROTEINS子集，随机划分训练/验证/测试集(70%/15%/15%)。

### 2.2 配置参数

训练轮次为100，学习率为0.01

```
class Config:
    # 数据集配置
    DATASET_NAMES = ['TUDataset']  
    TU_DATASET_NAME = 'PROTEINS'  # TUDataset中的具体数据集
    DATA_PATH = "D:/VSWorkSpace/Python/graph-task3/data"

    # 模型配置
    MODEL_TYPES = ['gcn', 'gat', 'sage', 'gin']  # 对比所有模型
    POOL_TYPES = ['avg', 'max', 'min']  # 对比池化方法
    HIDDEN_CHANNELS = 128
    NUM_LAYERS = 2
    HEADS = 8
    DROPOUT = 0.5

    # 训练配置
    EPOCHS = 100
    LR = 0.01
    WEIGHT_DECAY = 5e-4
    BATCH_SIZE = 32

    # 设备配置
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 随机种子
    SEED = 21
```

### 2.3 GNN模型

和前两个任务一样，支持四种GNN架构：GCN、GAT、GraphSAGE、GIN。并实现三种池化方法：平均池化、最大池化、最小池化

## 三、实验结果

1. **训练方式对比**：
   子图训练速度更慢，可能是实验使用的数据集规模较小，全图训练本身效率较高，且小批量处理增加了数据加载和模型前向/反向传播的开销。准确率方面，GCN和GraphSAGE在子图训练下表现更好，而GAT和GIN表现下降

2. **池化方法对比**：
   
   最大池化和最小池化通常优于平均池化，GIN模型配合最小池化在子图训练下取得最佳性能(0.8512)

![a653af17-b909-401c-a43d-949c54e0f2a2](D:\xwechat_files\wxid_ibguko4logw522_e810\temp\InputTemp\a653af17-b909-401c-a43d-949c54e0f2a2.png)


