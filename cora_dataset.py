import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Optional, Callable, Tuple
import torch.nn.functional as F

class CoraDataset(Dataset):
    def __init__(self, 
                 content_path: str,
                 cites_path: Optional[str] = None,
                 transform: Optional[Callable] = None,
                 target_transform: Optional[Callable] = None):
        """
        CORA引文网络数据集 - 使用torch.utils.data.Dataset重写
        
        Args:
            content_path: cora.content文件路径
            cites_path: cora.cites文件路径
            transform: 特征变换函数
            target_transform: 标签变换函数
        """
        self.transform = transform
        self.target_transform = target_transform
        
        print("🚀 初始化CORA数据集...")
        
        # 加载节点特征和标签
        self.features, self.labels, self.node_ids, self.label_names = self.load_content(content_path)
        
        # 创建节点ID到索引的映射
        self.node_to_idx = {node_id: idx for idx, node_id in enumerate(self.node_ids)}
        
        # 加载引用关系
        if cites_path and os.path.exists(cites_path):
            self.edge_index = self.load_cites(cites_path)
            print(f"✅ 加载了 {len(self.edge_index[0]) if self.edge_index is not None else 0} 条边")
        else:
            self.edge_index = None
            print("⚠️  未找到边文件或路径错误")
            
        # 创建标签映射
        self.label_to_idx = {label: idx for idx, label in enumerate(self.label_names)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        
        print(f"✅ 数据集加载完成: {len(self)}个样本, {self.get_feature_dim()}个特征, {self.get_num_classes()}个类别")
        print(f"📊 类别分布: {dict(zip(*np.unique(self.labels, return_counts=True)))}")
    
    def load_content(self, content_path: str) -> Tuple[np.ndarray, np.ndarray, list, list]:
        """
        加载cora.content文件
        
        文件格式: <paper_id> <word_attributes>+ <class_label>
        """
        data = []
        labels = []
        node_ids = []
        label_set = set()
        
        try:
            with open(content_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line: 
                        continue
                    
                    # 处理制表符或空格分隔
                    if '\t' in line:
                        items = line.split('\t')
                    else:
                        items = line.split()
                    
                    if len(items) < 3: 
                        print(f"⚠️  第{line_num}行数据格式不正确，跳过")
                        continue
                    
                    try:
                        # 第一个元素是论文ID
                        paper_id = items[0]
                        # 中间是特征向量（1433维）
                        features = list(map(int, items[1:-1]))
                        # 最后一个是类别标签
                        label = items[-1]
                        
                        # 验证特征维度
                        if len(features) != 1433:
                            print(f"⚠️  第{line_num}行特征维度不正确: {len(features)}，期望1433")
                            continue
                            
                        data.append(features)
                        labels.append(label)
                        node_ids.append(paper_id)
                        label_set.add(label)
                        
                    except (ValueError, IndexError) as e:
                        print(f"⚠️  第{line_num}行数据解析错误: {e}")
                        continue
                        
        except FileNotFoundError:
            print(f"❌ 文件未找到: {content_path}")
            print("💡 请检查文件路径是否正确")
            raise
        except Exception as e:
            print(f"❌ 读取文件时出错: {e}")
            raise
        
        if len(data) == 0:
            raise ValueError("❌ 未加载到任何有效数据，请检查文件格式")
            
        return (np.array(data, dtype=np.float32), 
                np.array(labels), 
                node_ids, 
                sorted(list(label_set)))
    
    def load_cites(self, cites_path: str) -> torch.Tensor:
        """
        加载cora.cites文件，构建边索引
        
        文件格式: <cited_paper_id> <citing_paper_id>
        """
        edges = []
        valid_edges = 0
        
        try:
            with open(cites_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line: 
                        continue
                    
                    parts = line.split()
                    if len(parts) != 2:
                        print(f"⚠️  第{line_num}行边格式不正确，跳过")
                        continue
                    
                    source_id, target_id = parts
                    
                    # 检查两个节点是否都在节点集合中
                    if source_id in self.node_to_idx and target_id in self.node_to_idx:
                        source_idx = self.node_to_idx[source_id]
                        target_idx = self.node_to_idx[target_id]
                        edges.append([source_idx, target_idx])
                        valid_edges += 1
                    else:
                        if line_num <= 5:  # 只显示前5个警告
                            print(f"⚠️  第{line_num}行包含未知节点，跳过")
                        
        except FileNotFoundError:
            print(f"❌ 边文件未找到: {cites_path}")
            return None
        except Exception as e:
            print(f"❌ 读取边文件时出错: {e}")
            return None
        
        print(f"✅ 有效边数量: {valid_edges}")
        if edges:
            return torch.tensor(edges, dtype=torch.long).t().contiguous()  # 转置为[2, num_edges]格式
        else:
            return None
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        
        Returns:
            feature_tensor: 特征张量 [feature_dim]
            label_tensor: 标签张量 [1]
        """
        feature = self.features[idx]
        label = self.labels[idx]
        label_idx = self.label_to_idx[label]
        
        # 转换为张量
        feature_tensor = torch.from_numpy(feature)
        label_tensor = torch.tensor(label_idx, dtype=torch.long)
        
        # 应用变换
        if self.transform:
            feature_tensor = self.transform(feature_tensor)
        if self.target_transform:
            label_tensor = self.target_transform(label_tensor)
            
        return feature_tensor, label_tensor
    
    def get_feature_dim(self):
        return self.features.shape[1]
    
    def get_num_classes(self):
        return len(self.label_names)
    
    def get_edge_index(self):
        return self.edge_index
    
    def get_label_mapping(self):
        return self.label_to_idx, self.idx_to_label

# 简单的分类模型（用于演示）
class CoraClassifier(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(CoraClassifier, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, output_dim)
        self.dropout = torch.nn.Dropout(0.5)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def main():
    print("=== CORA Dataset实现测试 ===\n")
    
    try:
        # 使用WSL环境下的路径
        content_path = '/home/bhlxxcxr666/cora1.content'
        cites_path = '/home/bhlxxcxr666/cora2.cites'
        
        # 检查文件是否存在
        if not os.path.exists(content_path):
            print(f"❌ 文件不存在: {content_path}")
            print("💡 请检查文件路径和文件名是否正确")
            print("💡 当前工作目录:", os.getcwd())
            print("💡 目录内容:", os.listdir('/home/bhlxxcxr666/'))
            return
        
        # 创建数据集实例
        dataset = CoraDataset(content_path=content_path, cites_path=cites_path)
        
        # 创建DataLoader - 与MNIST相同的使用方式
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)
        
        print(f"\n=== DataLoader测试 ===")
        print(f"数据集大小: {len(dataset)}")
        print(f"特征维度: {dataset.get_feature_dim()}")
        print(f"类别数量: {dataset.get_num_classes()}")
        
        # 测试几个batch
        for i, (features, labels) in enumerate(dataloader):
            print(f"Batch {i+1}: 特征形状 {features.shape}, 标签形状 {labels.shape}")
            if i == 2:  # 只显示前3个batch
                break
        
        print(f"\n=== 与MNIST对比 ===")
        print("MNIST使用: train_data = MNIST(root='./data', train=True, transform=transform)")
        print("CORA使用:  cora_data = CoraDataset(content_path='/home/bhlxxcxr666/cora1.content')")
        print("✅ 接口完全一致，符合torch.utils.data.Dataset规范!")
        
        # 演示简单的训练流程
        print(f"\n=== 训练演示 ===")
        model = CoraClassifier(
            input_dim=dataset.get_feature_dim(),
            hidden_dim=64,
            output_dim=dataset.get_num_classes()
        )
        
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        # 简单的一个训练步骤
        model.train()
        for batch_idx, (data, target) in enumerate(dataloader):
            if batch_idx >= 1:  # 只演示一个batch
                break
                
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            print(f"训练步骤 {batch_idx + 1}: 损失值 = {loss.item():.4f}")
        
        print("✅ 训练流程演示完成!")
        
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        print("💡 请检查:")
        print("   1. 文件路径是否正确")
        print("   2. 文件格式是否符合cora数据集标准")
        print("   3. 虚拟环境是否激活并安装了必要的包")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()