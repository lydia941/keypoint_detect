import torch
import torch.nn as nn

class KeypointDetector(nn.Module):
    def __init__(self):
        super(KeypointDetector, self).__init__()
        # 构建一个能够保持输入分辨率 (480x640) 的全卷积神经网络
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 最后一层输出通道为 1，直接对应单个热力图层
            nn.Conv2d(32, 1, kernel_size=1)
        )

    def forward(self, x):
        return self.features(x)

if __name__ == '__main__':
    # 脚本自测逻辑
    model = KeypointDetector()
    test_input = torch.randn(2, 3, 480, 640)
    test_output = model(test_input)
    print(f"输入尺寸: {test_input.shape}")
    print(f"输出热力图尺寸: {test_output.shape}")