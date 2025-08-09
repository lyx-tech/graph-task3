import os
import torch
from torch_geometric.datasets import TUDataset, ZINC
from torch_geometric.data import DataLoader, Dataset
from torch_geometric.transforms import Compose, NormalizeFeatures

class DataPreprocessor:
    def __init__(self, data_path, tu_dataset_name='PROTEINS'):
        # 设置数据路径
        self.data_path = data_path
        # 设置TU数据集名称
        self.tu_dataset_name = tu_dataset_name
        # 创建数据路径，如果已存在则忽略错误
        os.makedirs(data_path, exist_ok=True)
        
    def load_dataset(self, name):
        """加载并预处理数据集"""
        transform = Compose([NormalizeFeatures()])
        
        if name.lower() == 'tudataset':
            dataset = TUDataset(
                root=os.path.join(self.data_path, 'TUDataset'),
                name=self.tu_dataset_name,
                transform=transform
            )
        elif name.lower() == 'zinc':
            dataset = ZINC(
                root=os.path.join(self.data_path, 'ZINC'),
                subset=True,  # 使用12k子集
                transform=transform
            )
        else:
            raise ValueError(f"Unknown dataset: {name}")
        
        # 划分训练/验证/测试集
        dataset = self._split_dataset(dataset)
        return dataset
    
    def _split_dataset(self, dataset):
        """划分数据集为训练/验证/测试集"""
        num_graphs = len(dataset)
        train_ratio = 0.7
        val_ratio = 0.15
        
        # 检查标签
        all_labels = torch.cat([data.y for data in dataset])
        print(f"Unique labels in dataset: {torch.unique(all_labels)}")
        print(f"Label distribution: {torch.bincount(all_labels)}")

        # 随机打乱数据集
        indices = torch.randperm(num_graphs)
        
        train_end = int(num_graphs * train_ratio)
        val_end = train_end + int(num_graphs * val_ratio)
        
        # 创建划分列表 - 使用indices来获取随机顺序
        split = [''] * num_graphs  # 先创建空列表
        for i, idx in enumerate(indices):
            if i < train_end:
                split[idx] = 'train'
            elif i < val_end:
                split[idx] = 'val'
            else:
                split[idx] = 'test'
    
        # 将划分信息存储在数据集的split属性中
        dataset.split = split
        return dataset
    