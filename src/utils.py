import numpy as np
import cv2
import matplotlib.pyplot as plt

def generate_heatmap(keypoints, output_shape, sigma=2.0, num_classes=1):
    """
    根据离散的 2D 坐标点生成高斯热力图
    keypoints: 列表，包含所有关键点的坐标 [x, y]
    output_shape: 热力图的尺寸 (H, W)
    sigma: 高斯核的标准差，控制光斑的大小
    """
    h, w = output_shape
    heatmap = np.zeros((num_classes, h, w), dtype=np.float32)
    
    for pt in keypoints:
        x, y = int(pt[0]), int(pt[1])
        # 边界检查
        if x < 0 or x >= w or y < 0 or y >= h:
            continue
            
        # 生成网格
        grid_y, grid_x = np.mgrid[0:h, 0:w]
        
        # 计算高斯分布
        dist_sq = (grid_x - x) ** 2 + (grid_y - y) ** 2
        exponent = dist_sq / (2.0 * sigma ** 2)
        patch = np.exp(-exponent)
        
        # 取最大值以处理关键点重叠的情况
        heatmap[0] = np.maximum(heatmap[0], patch)
        
    return heatmap

def visualize_prediction(image, heatmap):
    """
    将预测的热力图叠加在原图上进行可视化
    """
    # ... 实现图像与热力图的融合及 matplotlib 绘图逻辑 ...
    pass