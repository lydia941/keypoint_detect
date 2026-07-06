import torch
import torch.nn as nn

class KeyNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(KeyNet, self).__init__()
        
        # ==========================================
        # 1. 编码器 (Encoder) - 提取高维语义特征并降维
        # ==========================================
        # 输入: 3 x 480 x 640 -> 输出: 32 x 240 x 320
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2) 
        )
        
        # 输入: 32 x 240 x 320 -> 输出: 64 x 120 x 160
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # ==========================================
        # 2. 瓶颈层 (Bottleneck) - 感受野最大，理解全局结构
        # ==========================================
        # 输入: 64 x 120 x 160 -> 输出: 128 x 120 x 160
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # ==========================================
        # 3. 解码器 (Decoder) - 上采样恢复分辨率，精准定位
        # ==========================================
        # 输入: 128 x 120 x 160 -> 输出: 64 x 240 x 320
        self.dec1_up = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1_conv = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # 输入: 64 x 240 x 320 -> 输出: 32 x 480 x 640
        self.dec2_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2_conv = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # ==========================================
        # 4. 输出层 (Output) - 压缩为热力图通道
        # ==========================================
        # 输入: 32 x 480 x 640 -> 输出: out_channels x 480 x 640
        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        # 编码
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        
        # 瓶颈
        b = self.bottleneck(e2)
        
        # 解码
        d1 = self.dec1_up(b)
        d1 = self.dec1_conv(d1)
        
        d2 = self.dec2_up(d1)
        d2 = self.dec2_conv(d2)
        
        # 输出热力图
        out = self.final_conv(d2)
        return out

if __name__ == '__main__':
    # 局部测试逻辑，确保尺寸完全对齐
    model = KeyNet(in_channels=3, out_channels=1)
    test_input = torch.randn(2, 3, 480, 640)
    test_output = model(test_input)
    print(f"KeyNet 输入尺寸: {test_input.shape}")
    print(f"KeyNet 输出热力图尺寸: {test_output.shape}") 
    print("网络结构连通性测试通过！")