import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from model import GNN
from preprocessing import DataPreprocessor
from train import Trainer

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

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

def plot_model_comparison(results, dataset_name, save_dir):
    """绘制模型对比图"""
    plt.figure(figsize=(15, 5))
    
    # 1. 测试准确率柱状图
    plt.subplot(1, 3, 1)
    for i, (model, res) in enumerate(results.items()):
        plt.bar(i, res['test_acc'], label=model.upper())
    plt.xticks(range(len(results)), [m.upper() for m in results.keys()])
    plt.ylabel('Test Accuracy')
    plt.title(f'{dataset_name} - Test Accuracy Comparison')
    plt.ylim(0, 1)
    
    # 2. 训练损失曲线
    plt.subplot(1, 3, 2)
    for model, res in results.items():
        plt.plot(res['train_losses'], label=model.upper())
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{dataset_name} - Training Loss')
    plt.legend()
    
    # 3. 测试准确率曲线
    plt.subplot(1, 3, 3)
    for model, res in results.items():
        plt.plot(res['test_accs'], label=model.upper())
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'{dataset_name} - Test Accuracy Progress')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'model_comparison_{dataset_name}.png'))
    plt.close()

def plot_pooling_comparison(results, dataset_name, model_type, save_dir):
    """绘制池化方法对比图"""
    plt.figure(figsize=(15, 5))
    
    # 1. 测试准确率柱状图
    plt.subplot(1, 3, 1)
    for i, (pool, res) in enumerate(results.items()):
        plt.bar(i, res['test_acc'], label=pool.upper())
    plt.xticks(range(len(results)), [p.upper() for p in results.keys()])
    plt.ylabel('Test Accuracy')
    plt.title(f'{model_type.upper()} on {dataset_name}\nPooling Method Comparison')
    plt.ylim(0, 1)
    
    # 2. 训练损失曲线
    plt.subplot(1, 3, 2)
    for pool, res in results.items():
        plt.plot(res['train_losses'], label=pool.upper())
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Training Loss by Pooling Method')
    plt.legend()
    
    # 3. 测试准确率曲线
    plt.subplot(1, 3, 3)
    for pool, res in results.items():
        plt.plot(res['test_accs'], label=pool.upper())
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'Test Accuracy by Pooling Method')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'pooling_comparison_{model_type}_{dataset_name}.png'))
    plt.close()

def plot_training_comparison(full_res, subgraph_res, dataset_name, model_type, save_dir):
    """绘制训练方式对比图"""
    plt.figure(figsize=(15, 5))
    
    # 1. 训练损失对比
    plt.subplot(1, 3, 1)
    plt.plot(full_res['train_losses'], label='Full Graph')
    plt.plot(subgraph_res['train_losses'], label='Subgraph')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Training Loss Comparison\n{model_type.upper()} on {dataset_name}')
    plt.legend()
    
    # 2. 验证准确率对比
    plt.subplot(1, 3, 2)
    plt.plot(full_res['val_accs'], label='Full Graph')
    plt.plot(subgraph_res['val_accs'], label='Subgraph')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.title(f'Validation Accuracy Comparison\n{model_type.upper()} on {dataset_name}')
    plt.legend()
    
    # 3. 测试准确率对比
    plt.subplot(1, 3, 3)
    plt.plot(full_res['test_accs'], label='Full Graph')
    plt.plot(subgraph_res['test_accs'], label='Subgraph')
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title(f'Test Accuracy Comparison\n{model_type.upper()} on {dataset_name}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'training_mode_comparison_{model_type}_{dataset_name}.png'))
    plt.close()

class ExperimentRunner:
    def __init__(self):
        self.config = Config()
        set_seed(self.config.SEED)
        self.preprocessor = DataPreprocessor(self.config.DATA_PATH, self.config.TU_DATASET_NAME)
        self.results = {}
        self.device = self.config.DEVICE
        os.makedirs("./results", exist_ok=True)

    def run_all_experiments(self):
        """运行所有实验"""
        for dataset_name in self.config.DATASET_NAMES:
            print(f"\n{'='*50}")
            print(f"Starting {dataset_name} experiments")
            print(f"{'='*50}")
            
            self.results[dataset_name] = self._run_single_dataset(dataset_name)
        
        self._save_results()
        self._print_final_summary()
        return self.results

    def _run_single_dataset(self, dataset_name):
        """运行单个数据集的完整实验"""
        dataset = self.preprocessor.load_dataset(dataset_name)
        
        dataset_results = {
            'full_graph': {},
            'subgraph': {},
            'pooling': {},
            'metadata': {
                'num_graphs': len(dataset),
                'num_classes': dataset.num_classes,
                'avg_nodes': np.mean([data.num_nodes for data in dataset]),
                'avg_edges': np.mean([data.num_edges for data in dataset])
            }
        }

        # 1. 运行不同模型的比较实验
        for model_type in self.config.MODEL_TYPES:
            print(f"\n>> Training {model_type.upper()} on {dataset_name}")
            
            # 运行不同池化方法的比较
            pool_results = {}
            for pool_type in self.config.POOL_TYPES:
                print(f"\n>>> Pooling Method: {pool_type.upper()}")
                
                model = self._init_model(model_type, dataset, pool_type)
                trainer = Trainer(model, dataset, 
                                *self._init_training_components(model))
                
                # 运行对比实验
                comp_res = trainer.run_comparison(epochs=self.config.EPOCHS)
                
                # 存储池化方法结果
                pool_results[pool_type] = {
                    'full_graph': comp_res['full_graph'],  # 注意键名与返回一致
                    'subgraph': comp_res['subgraph']
                }
                
                # 生成训练方式对比图
                plot_training_comparison(
                    comp_res['full_graph'], 
                    comp_res['subgraph'],
                    dataset_name=dataset_name,
                    model_type=model_type,
                    save_dir="D:/VSWorkSpace/Python/graph-task3/results"
                )
            
            # 存储模型结果（使用平均池化的结果作为代表）
            dataset_results['full_graph'][model_type] = pool_results['avg']['full_graph']
            dataset_results['subgraph'][model_type] = pool_results['avg']['subgraph']
            dataset_results['pooling'][model_type] = {
                pool: {
                        'full': res['full_graph'],
                        'subgraph': res['subgraph']
                    } for pool, res in pool_results.items()
                }
            
            # 生成池化方法对比图
            plot_pooling_comparison(
                # 只展示full_graph结果
                {pool: res['full_graph'] for pool, res in pool_results.items()},  
                dataset_name=dataset_name,
                model_type=model_type,
                save_dir="D:/VSWorkSpace/Python/graph-task3/results"
            )
        
        # 生成模型对比图
        for mode in ['full_graph', 'subgraph']:
            plot_model_comparison(
                dataset_results[mode],
                dataset_name=dataset_name,
                save_dir="D:/VSWorkSpace/Python/graph-task3/results"
            )
        
        return dataset_results

    def _init_model(self, model_type, dataset, pool_type='avg'):
        """初始化模型"""
        return GNN(
            model_type=model_type,
            in_channels=dataset.num_features,
            hidden_channels=self.config.HIDDEN_CHANNELS,
            out_channels=dataset.num_classes,
            num_layers=self.config.NUM_LAYERS,
            heads=self.config.HEADS,
            dropout=self.config.DROPOUT,
            pool_type=pool_type
        ).to(self.config.DEVICE)

    def _init_training_components(self, model):
        """初始化优化器和损失函数"""
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.LR,
            weight_decay=self.config.WEIGHT_DECAY
        )
        criterion = torch.nn.NLLLoss()
        device = self.device
        return optimizer, criterion, device

    def _save_results(self):
        """保存实验数据"""
        torch.save(self.results, "D:/VSWorkSpace/Python/graph-task3/results/experiment_results.pt")

    def _print_final_summary(self):
        """打印跨数据集的汇总结果"""
        print("\n=== FINAL SUMMARY ===")
        
        # 全图训练结果汇总
        print("\n[FULL GRAPH TRAINING]")
        print("Dataset\t\tModel\tTest Acc\tTime(sec/epoch)")
        print("-"*60)
        for dataset, res in self.results.items():
            for model, metrics in res['full_graph'].items():
                print(f"{dataset}\t{model.upper()}\t{metrics['test_acc']:.4f}\t\t{metrics['avg_train_time']:.4f}")
        
        # 子图训练结果汇总
        print("\n[SUBGRAPH TRAINING]")
        print("Dataset\t\tModel\tTest Acc\tTime(sec/epoch)\tSpeedup")
        print("-"*70)
        for dataset, res in self.results.items():
            for model, metrics in res['subgraph'].items():
                speedup = res['full_graph'][model]['avg_train_time'] / metrics['avg_train_time']
                print(f"{dataset}\t{model.upper()}\t{metrics['test_acc']:.4f}\t\t{metrics['avg_train_time']:.4f}\t\t{speedup:.1f}x")
        
        # 池化方法结果汇总
        print("\n[POOLING METHOD COMPARISON]")
        for dataset, res in self.results.items():
            print(f"\nDataset: {dataset}")
            print("Mode\tModel\tPool\tTest Acc")  # 添加模式说明
            print("-"*50)
            for model in self.config.MODEL_TYPES:
                for pool in self.config.POOL_TYPES:
                    # 打印全图结果
                    full_acc = res['pooling'][model][pool]['full']['test_acc']
                    print(f"Full\t{model.upper()}\t{pool.upper()}\t{full_acc:.4f}")
                    # 打印子图结果
                    sub_acc = res['pooling'][model][pool]['subgraph']['test_acc']
                    print(f"Sub\t{model.upper()}\t{pool.upper()}\t{sub_acc:.4f}")

if __name__ == '__main__':
    runner = ExperimentRunner()
    final_results = runner.run_all_experiments()