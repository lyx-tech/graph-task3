import torch
import torch.nn.functional as F
from torch.nn import Linear, Sequential, BatchNorm1d, ReLU
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv, global_mean_pool, global_max_pool, global_add_pool

class GNN(torch.nn.Module):
    def __init__(self, model_type, in_channels, hidden_channels, out_channels, 
                 num_layers=2, heads=8, dropout=0.5, pool_type='avg'):
        super().__init__()
        self.model_type = model_type
        self.dropout = dropout
        self.pool_type = pool_type
        self.convs = torch.nn.ModuleList()
        
        # 创建图卷积层
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            out_dim = hidden_channels
            
            if model_type == 'gcn':
                conv = GCNConv(in_dim, out_dim)
            elif model_type == 'gat':
                if i == num_layers - 1:
                    conv = GATConv(in_dim, out_dim, heads=1, dropout=dropout)
                else:
                    assert hidden_channels % heads == 0
                    conv = GATConv(in_dim, out_dim//heads, heads=heads, dropout=dropout)
            elif model_type == 'sage':
                conv = SAGEConv(in_dim, out_dim)
            elif model_type == 'gin':
                nn = Sequential(
                    Linear(in_dim, out_dim),
                    BatchNorm1d(out_dim),
                    ReLU(),
                    Linear(out_dim, out_dim)
                )
                conv = GINConv(nn)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            self.convs.append(conv)
        
        # 分类器
        self.classifier = Linear(hidden_channels, out_channels)
    
    def forward(self, x, edge_index, batch):
        # 节点特征转换
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 图池化
        if self.pool_type == 'avg':
            x = global_mean_pool(x, batch)
        elif self.pool_type == 'max':
            x = global_max_pool(x, batch)
        elif self.pool_type == 'min':
            x = -global_add_pool(-x, batch)  # min pooling通常通过-add(-x)实现
        else:
            raise ValueError(f"Unknown pooling type: {self.pool_type}")
        
        # 分类
        x = self.classifier(x)
        return F.log_softmax(x, dim=-1)