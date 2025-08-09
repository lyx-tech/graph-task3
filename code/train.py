import time
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from sklearn.metrics import accuracy_score

class Trainer:
    def __init__(self, model, dataset, optimizer, criterion, device):
        self.model = model
        self.dataset = dataset
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        
        # 准备数据加载器 - 使用dataset.split属性
        self.train_dataset = [data for data, s in zip(dataset, dataset.split) if s == 'train']
        self.val_dataset = [data for data, s in zip(dataset, dataset.split) if s == 'val']
        self.test_dataset = [data for data, s in zip(dataset, dataset.split) if s == 'test']
        
        self.full_train_loader = DataLoader(self.train_dataset, batch_size=len(self.train_dataset), shuffle=True)
        self.full_val_loader = DataLoader(self.val_dataset, batch_size=len(self.val_dataset), shuffle=False)
        self.full_test_loader = DataLoader(self.test_dataset, batch_size=len(self.test_dataset), shuffle=False)
        
        self.subgraph_train_loader = DataLoader(self.train_dataset, batch_size=32, shuffle=True)
        self.subgraph_val_loader = DataLoader(self.val_dataset, batch_size=32, shuffle=False)
        self.subgraph_test_loader = DataLoader(self.test_dataset, batch_size=32, shuffle=False)
        
        # 存储结果
        self.full_results = {
            'train_losses': [],
            'val_accs': [],
            'test_accs': [],
            'avg_train_time': 0
        }
        
        self.subgraph_results = {
            'train_losses': [],
            'val_accs': [],
            'test_accs': [],
            'avg_train_time': 0
        }
    
    def train_epoch(self, loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            out = self.model(batch.x, batch.edge_index, batch.batch)
            loss = self.criterion(out, batch.y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        
        return total_loss / len(loader)
    
    def evaluate(self, loader):
        """评估模型性能"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                out = self.model(batch.x, batch.edge_index, batch.batch)
                pred = out.argmax(dim=-1)
                correct += int((pred == batch.y).sum())
                total += int(batch.y.size(0))
        
        return correct / total
    
    def run_comparison(self, epochs=100):
        """运行全图和子图训练的比较"""
        print("\n=== Training Full Graph ===")
        full_res = self._train_loop(epochs, full_graph=True)
        
        print("\n=== Training with Subgraph Sampling ===")
        subgraph_res = self._train_loop(epochs, full_graph=False)
        
        return {
            'full_graph': full_res, 
            'subgraph': subgraph_res
        }
    
    def _train_loop(self, epochs, full_graph=True):
        """统一的训练循环"""
        best_val_acc = 0
        test_acc = 0
        train_times = []
        metrics = {
            'train_losses': [],
            'val_accs': [],
            'test_accs': []
        }
        
        # 选择数据加载器
        train_loader = self.full_train_loader if full_graph else self.subgraph_train_loader
        val_loader = self.full_val_loader if full_graph else self.subgraph_val_loader
        test_loader = self.full_test_loader if full_graph else self.subgraph_test_loader
        
        for epoch in range(1, epochs + 1):
            start_time = time.time()
            
            # 训练
            loss = self.train_epoch(train_loader)
            metrics['train_losses'].append(loss)
            train_time = time.time() - start_time
            train_times.append(train_time)
            
            # 验证和测试
            val_acc = self.evaluate(val_loader)
            current_test_acc = self.evaluate(test_loader)
            
            metrics['val_accs'].append(val_acc)
            metrics['test_accs'].append(current_test_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                test_acc = current_test_acc
            
            if epoch % 10 == 0:
                mode = "FullGraph" if full_graph else "Subgraph"
                print(f'{mode} Epoch: {epoch:03d}, Loss: {loss:.4f}, '
                      f'Val: {val_acc:.4f}, Test: {current_test_acc:.4f}, '
                      f'Time: {train_time:.2f}s')
        
        # 计算平均训练时间
        avg_train_time = np.mean(train_times)
        
        return {
            'val_acc': best_val_acc,
            'test_acc': test_acc,
            'avg_train_time': avg_train_time,
            **metrics
        }