import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """(Conv2d => BatchNorm => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()
        
        # ==========================================
        # 1. 编码器 (Encoder) - 下采样
        # ==========================================
        # [B, 3, 480, 640] -> [B, 32, 480, 640]
        self.inc = DoubleConv(in_channels, 32)
        # [B, 32, 480, 640] -> [B, 64, 240, 320]
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))
        # [B, 64, 240, 320] -> [B, 128, 120, 160]
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        
        # ==========================================
        # 2. 瓶颈层 (Bottleneck)
        # ==========================================
        # [B, 128, 120, 160] -> [B, 256, 60, 80]
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        
        # ==========================================
        # 3. 解码器 (Decoder) - 上采样 + 跳跃连接
        # ==========================================
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(256, 128) # 128(上采样) + 128(跳跃连接) = 256
        
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(128, 64)  # 64(上采样) + 64(跳跃连接) = 128
        
        self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(64, 32)   # 32(上采样) + 32(跳跃连接) = 64
        
        # ==========================================
        # 4. 输出层 (Output)
        # ==========================================
        # 将 32 个特征通道压缩为 1 个热力图通道
        self.outc = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        # --- 编码路径 (保存中间特征用于跳跃连接) ---
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        
        # --- 解码路径 (包含 torch.cat 跳跃连接) ---
        x = self.up1(x4)
        x = self.conv_up1(torch.cat([x3, x], dim=1)) # 拼接尺度 120x160
        
        x = self.up2(x)
        x = self.conv_up2(torch.cat([x2, x], dim=1)) # 拼接尺度 240x320
        
        x = self.up3(x)
        x = self.conv_up3(torch.cat([x1, x], dim=1)) # 拼接尺度 480x640
        
        logits = self.outc(x)
        return logits

if __name__ == '__main__':
    # 局部测试，确保 U-Net 完美适配你的图像尺寸
    model = UNet(in_channels=3, out_channels=1)
    test_input = torch.randn(2, 3, 480, 640)
    test_output = model(test_input)
    print(f"U-Net 输入尺寸: {test_input.shape}")
    print(f"U-Net 输出热力图尺寸: {test_output.shape}")