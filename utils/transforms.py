#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像变换工具模块
提供训练和验证时的图像预处理变换
"""

import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import random
from PIL import Image
import numpy as np

class DualModalTransform:
    """双模态变换类，针对sketch和natural图像的不同特性进行优化"""
    
    def __init__(self, sketch_transform, natural_transform, shared_geometric=True):
        """
        Args:
            sketch_transform: 草图专用变换
            natural_transform: 自然图像专用变换
            shared_geometric: 是否共享几何变换（旋转、翻转等）
        """
        self.sketch_transform = sketch_transform
        self.natural_transform = natural_transform
        self.shared_geometric = shared_geometric
    
    def __call__(self, sketch_img, natural_img):
        """对两个模态应用针对性的变换"""
        if self.shared_geometric:
            seed = random.randint(0, 2**32 - 1)
            
            random.seed(seed)
            torch.manual_seed(seed)
            sketch_transformed = self.sketch_transform(sketch_img)
            
            random.seed(seed)
            torch.manual_seed(seed)
            natural_transformed = self.natural_transform(natural_img)
        else:
            sketch_transformed = self.sketch_transform(sketch_img)
            natural_transformed = self.natural_transform(natural_img)
        
        return sketch_transformed, natural_transformed

class RandomHorizontalFlipDual:
    """双模态随机水平翻转"""
    
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, sketch_img, natural_img):
        if random.random() < self.p:
            sketch_img = F.hflip(sketch_img)
            natural_img = F.hflip(natural_img)
        return sketch_img, natural_img

class RandomRotationDual:
    """双模态随机旋转"""
    
    def __init__(self, degrees):
        self.degrees = degrees
    
    def __call__(self, sketch_img, natural_img):
        angle = random.uniform(-self.degrees, self.degrees)
        sketch_img = F.rotate(sketch_img, angle)
        natural_img = F.rotate(natural_img, angle)
        return sketch_img, natural_img

def get_transforms(train=True, image_size=224, modality='natural'):
    """获取图像变换
    
    Args:
        train (bool): 是否为训练模式
        image_size (int): 图像尺寸
        modality (str): 模态类型 ('sketch', 'natural')
    
    Returns:
        torchvision.transforms.Compose: 变换组合
    """
    
    if train:
        if modality == 'sketch':
            transform_list = [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),  # 草图可以承受更大的旋转
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.1, 0.1),  # 轻微平移
                    scale=(0.9, 1.1),      # 轻微缩放
                    shear=5                # 轻微剪切
                ),
                transforms.ColorJitter(
                    brightness=0.1,  # 草图对亮度变化更敏感
                    contrast=0.3,    # 可以增强对比度
                    saturation=0.1,  # 草图饱和度变化要小
                    hue=0.05         # 色调变化要小
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ]
        else:  # natural images
            transform_list = [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.3,  # 自然图像可以承受更大的亮度变化
                    contrast=0.3,
                    saturation=0.3,  # 更丰富的饱和度变化
                    hue=0.1          # 适度的色调变化
                ),
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
                ], p=0.2),  # 随机高斯模糊
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ]
    else:
        transform_list = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ]
    
    return transforms.Compose(transform_list)

def get_dual_modal_transforms(train=True, image_size=224, shared_geometric=True):
    """获取双模态变换
    
    Args:
        train (bool): 是否为训练模式
        image_size (int): 图像尺寸
        shared_geometric (bool): 是否共享几何变换
    
    Returns:
        DualModalTransform: 双模态变换对象
    """
    
    sketch_transform = get_transforms(train=train, image_size=image_size, modality='sketch')
    natural_transform = get_transforms(train=train, image_size=image_size, modality='natural')
    
    return DualModalTransform(sketch_transform, natural_transform, shared_geometric)

def denormalize_tensor(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """反归一化张量用于可视化
    
    Args:
        tensor (torch.Tensor): 归一化的图像张量
        mean (list): 归一化均值
        std (list): 归一化标准差
    
    Returns:
        torch.Tensor: 反归一化的张量
    """
    
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    
    tensor = tensor * std + mean
    
    tensor = torch.clamp(tensor, 0, 1)
    
    return tensor

def tensor_to_pil(tensor):
    """将张量转换为PIL图像
    
    Args:
        tensor (torch.Tensor): 图像张量 [C, H, W]
    
    Returns:
        PIL.Image: PIL图像
    """
    
    tensor = denormalize_tensor(tensor)
    
    numpy_image = tensor.permute(1, 2, 0).numpy()
    numpy_image = (numpy_image * 255).astype(np.uint8)
    
    pil_image = Image.fromarray(numpy_image)
    
    return pil_image

def create_grid_image(tensors, nrow=4):
    """创建图像网格
    
    Args:
        tensors (list): 图像张量列表
        nrow (int): 每行图像数量
    
    Returns:
        PIL.Image: 网格图像
    """
    
    from torchvision.utils import make_grid
    
    denorm_tensors = [denormalize_tensor(t) for t in tensors]
    
    grid = make_grid(denorm_tensors, nrow=nrow, padding=2, normalize=False)
    
    grid_image = tensor_to_pil(grid)
    
    return grid_image

TRAIN_TRANSFORMS = get_transforms(train=True)
VAL_TRANSFORMS = get_transforms(train=False)
SKETCH_TRAIN_TRANSFORMS = get_transforms(train=True, modality='sketch')
SKETCH_VAL_TRANSFORMS = get_transforms(train=False, modality='sketch')
NATURAL_TRAIN_TRANSFORMS = get_transforms(train=True, modality='natural')
NATURAL_VAL_TRANSFORMS = get_transforms(train=False, modality='natural')
DUAL_TRAIN_TRANSFORMS = get_dual_modal_transforms(train=True)
DUAL_VAL_TRANSFORMS = get_dual_modal_transforms(train=False)

__all__ = [
    'get_transforms',
    'get_dual_modal_transforms',
    'DualModalTransform',
    'RandomHorizontalFlipDual',
    'RandomRotationDual',
    'denormalize_tensor',
    'tensor_to_pil',
    'create_grid_image',
    'TRAIN_TRANSFORMS',
    'VAL_TRANSFORMS',
    'DUAL_TRAIN_TRANSFORMS',
    'DUAL_VAL_TRANSFORMS'
]