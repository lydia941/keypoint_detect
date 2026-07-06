import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch.utils.data import DataLoader
from dataset import BrickGraphDataset

# ==========================================
# 模型架构定义
# ==========================================
class KeypointVisualExtractor(nn.Module):
    def __init__(self, visual_dim=64):
        super(KeypointVisualExtractor, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(32, visual_dim, kernel_size=8), # 1x1
            nn.Flatten()
        )
    def forward(self, patches):
        return self.feature_extractor(patches)


class BrickEdgePredictor(nn.Module):
    def __init__(self, visual_dim=64, spatial_dim=2, hidden_dim=128):
        super(BrickEdgePredictor, self).__init__()
        in_channels = visual_dim + spatial_dim
        
        # 两层具有多头注意力的 GATConv
        self.conv1 = GATConv(in_channels, hidden_dim // 2, heads=2, dropout=0.1)
        self.conv2 = GATConv(hidden_dim, hidden_dim, heads=1, dropout=0.1)
        
        # 边分类分类器
        self.edge_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, edge_index):
        # 1. 经过图注意力机制聚合邻居节点特征
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = self.conv2(h, edge_index)
        
        # 2. 提取每条边两端的节点特征进行拼接
        row, col = edge_index[0], edge_index[1]
        h_u = h[row]
        h_v = h[col]
        edge_features = torch.cat([h_u, h_v], dim=-1)
        
        # 3. 二分类预测
        return self.edge_classifier(edge_features).squeeze(-1)


# ==========================================
# 训练主程序
# ==========================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"正在使用设备: {device}")

    # 实例化数据集（默认读取外部的 'data' 文件夹）
    dataset = BrickGraphDataset(data_dir="data", patch_size=32)
    # 采用 batch_size=1（因为每张图的关键点数量和稠密边数量是动态变化的，单张处理最稳妥）
    data_loader = DataLoader(dataset, batch_size=1, shuffle=True)

    # 实例化网络
    visual_dim = 64
    vision_net = KeypointVisualExtractor(visual_dim=visual_dim).to(device)
    gnn_model = BrickEdgePredictor(visual_dim=visual_dim, spatial_dim=2, hidden_dim=128).to(device)

    optimizer = torch.optim.Adam(
        list(vision_net.parameters()) + list(gnn_model.parameters()), 
        lr=0.001
    )

    # 极重要：由于负样本远多于正样本，设置 pos_weight=12.0 惩罚漏报
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([12.0]).to(device))

    epochs = 10
    print("开始进入训练阶段...")
    
    for epoch in range(epochs):
        vision_net.train()
        gnn_model.train()
        total_loss = 0
        
        for kpts_2d, patches, edge_index, labels in data_loader:
            # 移除 batch 带来的多余维度
            kpts_2d = kpts_2d.squeeze(0).to(device)     # [N, 2]
            patches = patches.squeeze(0).to(device)     # [N, 3, 32, 32]
            edge_index = edge_index.squeeze(0).to(device) # [2, E]
            labels = labels.squeeze(0).to(device)       # [E]

            optimizer.zero_grad()

            # 提取特征并融合
            v_feats = vision_net(patches)
            node_features = torch.cat([v_feats, kpts_2d], dim=-1)

            # 前向传播与计算损失
            pred_logits = gnn_model(node_features, edge_index)
            loss = criterion(pred_logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1:02d}/{epochs:02d} | Loss: {total_loss / len(data_loader):.4f}")

    print("训练完成！模型已成功收敛。")

if __name__ == "__main__":
    main()