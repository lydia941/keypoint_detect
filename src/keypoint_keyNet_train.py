import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt  # 引入绘图库


# 导入同级目录下的模块
from dataset import LegoKeypointDataset
from keypoint_keyNet_model import KeyNet

import torch  # 💡 确保你的 train.py 顶部或者该函数上方导入了 torch

def show_results(image_tensor, gt_heatmap, pred_heatmap):
    """将图像、真实热力图、预测热力图可视化弹窗显示"""
    img = image_tensor[0].permute(1, 2, 0).cpu().numpy()
    
    # GT 和预测图都直接转 numpy，不再过 sigmoid
    gt = gt_heatmap[0, 0].cpu().numpy()
    pred = pred_heatmap[0, 0].detach().cpu().numpy()
    
    plt.figure(figsize=(15, 5))
    
    # 1. 原始图片
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(img)
    plt.axis('off')
    
    # 2. 真实标注的热力图（统一锁死 0~1）
    plt.subplot(1, 3, 2)
    plt.title("Ground Truth Heatmap")
    plt.imshow(gt, cmap='jet', vmin=0, vmax=1)
    plt.axis('off')
    
    # 3. 模型预测的热力图
    plt.subplot(1, 3, 3)
    plt.title("Predicted Heatmap")
    
    # 🛠️ 移除 sigmoid，直接锁死 0~1 范围显示
    im = plt.imshow(pred, cmap='jet', vmin=0, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04) 
    plt.axis('off')
    
    plt.show()
    
def train():
    # 自动定位到数据目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_directory = os.path.abspath(os.path.join(script_dir, '../data'))
    
    print(f"=== 成功自动定位到数据目录: {data_directory} ===")
    
    # 1. 载入数据集
    try:
        train_dataset = LegoKeypointDataset(data_dir=data_directory, use_noisy_img=False)
    except Exception as e:
        print(f"数据初始化失败: {e}")
        return
        
    if len(train_dataset) == 0:
        print("错误：data/images 文件夹为空，请确认里面有合成的 .png 文件。")
        return
        
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, drop_last=False)
    
    # 2. 初始化模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = KeyNet(in_channels=3, out_channels=1).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    print(f"当前运行设备: {device}")
    print("模型加载完成，开始训练...\n")
    
    model.train()
    for epoch in range(15):
        for batch_idx, (images, heatmaps) in enumerate(train_loader):
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, heatmaps)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            print(f"Batch [{batch_idx+1}/{len(train_loader)}] | Loss: {loss.item():.6f}")
            
            # 🌟 每轮训练完第一个 Batch 后，弹窗可视化热力图结果
            
                
            
    print("\n🎉 运行成功！")
    print("\n📊 正在生成可视化热力图弹窗，请查看屏幕上弹出的窗口...")
    show_results(images, heatmaps, outputs)

if __name__ == '__main__':
    train()