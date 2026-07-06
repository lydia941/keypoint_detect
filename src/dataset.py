import os
import json
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms

#adjacencies prediction
class BrickGraphDataset(Dataset):
    def __init__(self, data_dir="data", patch_size=32):
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.anno_dir = os.path.join(data_dir, "annotations")
        self.img_dir = os.path.join(data_dir, "images")
        self.filenames = [f.split('.')[0] for f in os.listdir(self.anno_dir) if f.endswith('.json')]
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 标准 3D 长方体 8 个顶点的经典网格拓扑连接边（单体内部结构）
        # 0-3为底面，4-7为顶面
        self.cube_edges = [
            (0,1), (1,2), (2,3), (3,0), # 底面 4 条边
            (4,5), (5,6), (6,7), (7,4), # 顶面 4 条边
            (0,4), (1,5), (2,6), (3,7)  # 侧面 4 条垂直边
        ]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]
        
        # 1. 读取 JSON 标注
        with open(os.path.join(self.anno_dir, f"{name}.json"), 'r') as f:
            meta = json.load(f)
            
        # 2. 读取 RGB 图像
        img_path = os.path.join(self.img_dir, meta["image"])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        H, W, _ = image.shape

        # 3. 解析相机外参和内参（此处用作假设：模拟 Task 2.2 已经完成了 3D 到 2D 的准确投影）
        # 假设这里直接模拟 Task 2.2 预测出来的 2D 关键点集合。
        # 我们按顺序把所有物体的 8 个 2D 点拉平放入一个大列表中。
        all_kpts_2d = []
        node_to_obj_and_local_idx = [] # 记录全局节点编号到物体和局部角点编号的映射
        
        intrinsic = np.array(meta["camera"]["intrinsic_matrix"])
        w2c = np.array(meta["camera"]["extrinsic"]["world_to_camera_matrix"])

        for obj_idx, obj in enumerate(meta["objects"]):
            # 获取 3D 边界框的 8 个世界坐标点
            corners_3d = np.array(obj["bbox_3d_corners"])
            
            # 世界坐标 -> 相机坐标 -> 2D 像素坐标投影
            ones = np.ones((8, 1))
            corners_3d_homo = np.hstack((corners_3d, ones)) # [8, 4]
            corners_cam = (w2c @ corners_3d_homo.T).T # [8, 4]
            corners_cam = corners_cam[:, :3] / corners_cam[:, 3:] # [8, 3]
            
            pts_2d = (intrinsic @ corners_cam.T).T
            pts_2d = pts_2d[:, :2] / pts_2d[:, 2:] # [8, 2] 像素坐标
            
            for local_idx, pt in enumerate(pts_2d):
                all_kpts_2d.append(pt)
                node_to_obj_and_local_idx.append((obj_idx, local_idx))
                
        all_kpts_2d = np.array(all_kpts_2d, dtype=np.float32)
        num_nodes = len(all_kpts_2d)

        # 4. 提取每个关键点周围的局部图像 Patch
        patches = []
        pad = self.patch_size // 2
        # 边缘填充以防越界
        padded_img = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[0,0,0])
        
        for pt in all_kpts_2d:
            x, y = int(pt[0]) + pad, int(pt[1]) + pad
            patch = padded_img[y-pad:y+pad, x-pad:x+pad]
            # 缩放至固定大小
            patch = cv2.resize(patch, (self.patch_size, self.patch_size))
            patch = self.transform(patch)
            patches.append(patch)
            
        patches = torch.stack(patches) # [N, 3, 32, 32]

        # 5. 归一化 2D 坐标作为空间特征
        kpts_2d_norm = all_kpts_2d.copy()
        kpts_2d_norm[:, 0] /= W
        kpts_2d_norm[:, 1] /= H
        kpts_2d_norm = torch.tensor(kpts_2d_norm, dtype=torch.float32)

        # 6. 构建图结构：全连接图用于 GNN 内部通信
        adj = torch.ones((num_nodes, num_nodes))
        edge_index = adj.nonzero().t().contiguous()

        # 7. 构建真值连接关系（Labels）
        # 遍历稠密图里的每一条边，判断它是否是真实的单体内部拓扑连接
        labels = []
        for i in range(edge_index.size(1)):
            u = edge_index[0, i].item()
            v = edge_index[1, i].item()
            
            obj_u, local_u = node_to_obj_and_local_idx[u]
            obj_v, local_v = node_to_obj_and_local_idx[v]
            
            # 条件：属于同一个积木，且两者的局部角点编号在立体的12条主棱边上
            if obj_u == obj_v and ((local_u, local_v) in self.cube_edges or (local_v, local_u) in self.cube_edges):
                labels.append(1.0)
            else:
                labels.append(0.0)
                
        labels = torch.tensor(labels, dtype=torch.float32)

        return kpts_2d_norm, patches, edge_index, labels

#keypoint detection
# import os
# import json
# import cv2
# import torch
# from torch.utils.data import Dataset
# import numpy as np

# def project_3d_to_2d(bbox_corners_local, obj_loc, obj_rot, world_to_cam_mat, K):
#     """
#     通过纯矩阵变换将局部 3D 角点投影到 2D 像素平面
#     """
#     # 1. 构造物体局部到世界坐标系的变换矩阵 (Local -> World)
#     rx, ry, rz = obj_rot
#     Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
#     Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
#     Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
#     R_obj = Rz @ Ry @ Rx
#     T_obj = np.array(obj_loc)
    
#     # 将局部角点变换到世界坐标系
#     bbox_corners_local = np.array(bbox_corners_local)
#     world_pts = (R_obj @ bbox_corners_local.T).T + T_obj
    
#     # 2. 从世界坐标系变换到 Blender 相机坐标系 (World -> Camera)
#     world_pts_homo = np.hstack((world_pts, np.ones((len(world_pts), 1))))
#     cam_pts_homo = (world_to_cam_mat @ world_pts_homo.T).T
    
#     # Blender 相机坐标系转换到 OpenCV 规范 (右X, 下Y, 前Z)
#     cam_pts_opencv = np.zeros((len(cam_pts_homo), 3))
#     cam_pts_opencv[:, 0] =  cam_pts_homo[:, 0]   # X
#     cam_pts_opencv[:, 1] = -cam_pts_homo[:, 1]   # Y = -Y_blender
#     cam_pts_opencv[:, 2] = -cam_pts_homo[:, 2]   # Z = -Z_blender

#     # 3. 利用内参矩阵投影到 2D 像素平面
#     pixel_pts_homo = (K @ cam_pts_opencv.T).T
    
#     z = pixel_pts_homo[:, 2:3]
#     z = np.where(z == 0, 1e-6, z)
#     pixel_pts = pixel_pts_homo[:, :2] / z
    
#     return pixel_pts

# def generate_heatmap(keypoints, shape, sigma=7.0):
#     """根据 2D 坐标绘制高斯热力图"""
#     h, w = shape
#     heatmap = np.zeros((1, h, w), dtype=np.float32)
#     for kp in keypoints:
#         x, y = int(round(kp[0])), int(round(kp[1]))
#         if 0 <= x < w and 0 <= y < h:
#             th = int(3 * sigma)
#             x_min, x_max = max(0, x - th), min(w, x + th + 1)
#             y_min, y_max = max(0, y - th), min(h, y + th + 1)
            
#             x_grid = np.arange(x_min, x_max)
#             y_grid = np.arange(y_min, y_max)
#             xv, yv = np.meshgrid(x_grid, y_grid)
            
#             gaussian = np.exp(-((xv - x)**2 + (yv - y)**2) / (2 * sigma**2))
#             heatmap[0, y_min:y_max, x_min:x_max] = np.maximum(
#                 heatmap[0, y_min:y_max, x_min:x_max], gaussian
#             )
#     return heatmap

# class LegoKeypointDataset(Dataset):
#     # 【核心修正】在这里加上了 use_noisy_img=False 参数，完美兼容你的 train_keypoint.py 脚本
#     def __init__(self, data_dir, transform=None, use_noisy_img=False):
#         self.data_dir = os.path.abspath(data_dir)
#         self.img_dir = os.path.join(self.data_dir, 'images')
#         self.anno_dir = os.path.join(self.data_dir, 'annotations')
#         self.use_noisy_img = use_noisy_img
        
#         if not os.path.exists(self.img_dir):
#             raise FileNotFoundError(f"找不到图像目录: {self.img_dir}")
            
#         self.img_names = sorted([f for f in os.listdir(self.img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
#         self.transform = transform

#     def __len__(self):
#         return len(self.img_names)

#     def __getitem__(self, idx):
#         img_name = self.img_names[idx]
#         img_path = os.path.join(self.img_dir, img_name)
        
#         # 加载图像
#         image = cv2.imread(img_path)
#         image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#         h, w, _ = image.shape
        
#         # 寻找对应的 JSON 标注文件
#         base_name = os.path.splitext(img_name)[0]
#         json_path = os.path.join(self.anno_dir, f"{base_name}.json")
        
#         keypoints = []
#         if os.path.exists(json_path):
#             with open(json_path, 'r', encoding='utf-8') as f:
#                 meta_data = json.load(f)
            
#             # 如果主脚本要求开启 use_noisy_img 且 JSON 中有噪声图字段，则动态替换图像路径
#             if self.use_noisy_img and 'image_noisy' in meta_data:
#                 noisy_img_path = os.path.join(self.img_dir, meta_data['image_noisy'])
#                 if os.path.exists(noisy_img_path):
#                     image = cv2.imread(noisy_img_path)
#                     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
#             # 解析相机矩阵和外参
#             K = np.array(meta_data['camera']['intrinsic_matrix'])
#             world_to_cam_mat = np.array(meta_data['camera']['extrinsic']['world_to_camera_matrix'])
            
#             # 遍历每个乐高积木并投影 3D 角点
#             for obj in meta_data.get('objects', []):
#                 obj_loc = obj.get('location', [0.0, 0.0, 0.0])
#                 obj_rot = obj.get('rotation_euler', [0.0, 0.0, 0.0])
#                 bbox_corners_local = obj.get('bbox_3d_corners', [])
                
#                 if len(bbox_corners_local) == 8:
#                     pixel_kps = project_3d_to_2d(
#                         bbox_corners_local, obj_loc, obj_rot, world_to_cam_mat, K
#                     )
#                     keypoints.extend(pixel_kps)
        
#         # 渲染高斯热力图
#         if len(keypoints) == 0:
#             heatmap = np.zeros((1, h, w), dtype=np.float32)
#         else:
#             heatmap = generate_heatmap(keypoints, (h, w), sigma=4.0)
            
#         image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
#         heatmap_tensor = torch.from_numpy(heatmap).float()
        
#         if self.transform:
#             image_tensor = self.transform(image_tensor)
            
#         return image_tensor, heatmap_tensor