import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """Hourglass 网络的基础组件：残差块"""
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 如果输入和输出通道数不一致，需要一个 1x1 卷积来匹配维度以便相加
        self.skip = nn.Sequential()
        if in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = self.skip(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out, inplace=True)

class HourglassModule(nn.Module):
    """单个沙漏模块：对称的下采样与上采样融合"""
    def __init__(self, depth, channels):
        super(HourglassModule, self).__init__()
        self.depth = depth
        
        # 编码器（下采样）
        self.down_convs = nn.ModuleList([ResidualBlock(channels, channels) for _ in range(depth)])
        self.pools = nn.ModuleList([nn.MaxPool2d(2, 2) for _ in range(depth)])
        
        # 底部瓶颈层
        self.bottleneck = ResidualBlock(channels, channels)
        
        # 解码器（上采样）
        self.up_convs = nn.ModuleList([ResidualBlock(channels, channels) for _ in range(depth)])
        # 跳跃连接
        self.skip_convs = nn.ModuleList([ResidualBlock(channels, channels) for _ in range(depth)])

    def forward(self, x):
        skip_features = []
        
        # 1. 深入沙漏
        for i in range(self.depth):
            skip = self.skip_convs[i](x)
            skip_features.append(skip)
            x = self.down_convs[i](x)
            x = self.pools[i](x)
            
        # 2. 沙漏底部
        x = self.bottleneck(x)
        
        # 3. 走出沙漏（上采样并与跳跃连接相加）
        for i in range(self.depth - 1, -1, -1):
            target_size = skip_features[i].shape[2:] 
            x = F.interpolate(x, size=target_size, mode='nearest')
            x = x + skip_features[i]  # 💡 核心差异：Hourglass 是相加，而 UNet 是拼接
            x = self.up_convs[i](x)
            
        return x

class HourglassNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, num_stacks=2, hg_depth=4, hg_channels=64):
        super(HourglassNet, self).__init__()
        
        # 1. 初始降维 (Stem)：大幅减少后续的显存消耗
        # 480x640 -> 经过两次 stride=2 -> 特征图变为 120x160
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResidualBlock(64, hg_channels),
            nn.MaxPool2d(2, 2)
        )
        
        # 2. 堆叠的沙漏模块
        self.num_stacks = num_stacks
        self.hgs = nn.ModuleList([HourglassModule(hg_depth, hg_channels) for _ in range(num_stacks)])
        
        # 3. 输出头部
        self.out_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hg_channels, hg_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(hg_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(hg_channels, out_channels, kernel_size=1)
            ) for _ in range(num_stacks)
        ])
        
        # 4. 强制放大回原图尺寸，完美对接现有的 Ground Truth (120x160 -> 480x640)
        self.final_upsample = nn.Upsample(scale_factor=4.0, mode='bilinear', align_corners=False)

    def forward(self, x):
        x = self.stem(x)
        
        outputs = []
        for i in range(self.num_stacks):
            hg_feat = self.hgs[i](x)
            out = self.out_convs[i](hg_feat)
            
            # 恢复到与标签热力图相同的大小
            out_resized = self.final_upsample(out)
            outputs.append(out_resized)
            
        # 作为直接的替换组件，我们只返回最终级的预测结果
        return outputs[-1]

if __name__ == '__main__':
    # 尺寸校验测试
    model = HourglassNet(in_channels=3, out_channels=1)
    test_input = torch.randn(2, 3, 480, 640)
    test_output = model(test_input)
    print(f"Hourglass 输入尺寸: {test_input.shape}")
    print(f"Hourglass 输出尺寸: {test_output.shape}") 
    print("沙漏网络组装完成，连通性测试通过！")