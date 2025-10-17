import torch
import torch.nn as nn
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import random
from collections import defaultdict


class CIRLDualModalDataset(Dataset):
    
    def __init__(self, data_root: str, split: str = 'train',
                 sketch_transform=None, natural_transform=None,
                 image_size: int = 224, fold_idx: int = 0, total_folds: int = 8,
                 pairing_strategy: str = 'balanced', validation_mode: str = 'retrieval'):
        """
        Initialize dual-modal dataset

        Args:
            data_root: Root directory containing query (sketch) and gallery (natural) folders
            split: Dataset split ('train', 'val', 'test')
            sketch_transform: Transform for sketch images
            natural_transform: Transform for natural images
            image_size: Target image size
            fold_idx: Current fold index for cross-validation
            total_folds: Total number of folds
            pairing_strategy: Strategy for pairing sketch-natural images
            validation_mode: Validation mode ('retrieval' for cross-class retrieval, 'standard' for leave-one-out)
        """
        self.data_root = Path(data_root)
        self.split = split
        self.sketch_transform = sketch_transform
        self.natural_transform = natural_transform
        self.image_size = image_size
        self.fold_idx = fold_idx
        self.total_folds = total_folds
        self.pairing_strategy = pairing_strategy
        self.validation_mode = validation_mode
        
        self.classes = self._get_all_classes()
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.num_classes = len(self.classes)
        
        if self.split == 'train':
            self.paired_data = self._load_paired_data()
        else:
            self.paired_data = []  # Not needed for validation in retrieval mode

        self.data_list = self._split_data_for_fold()

        if self.split in ['val', 'test'] and len(self.data_list) == 0:
            print(f"警告: 验证集为空，尝试直接加载数据...")
            self.data_list = self._load_validation_data_directly()

        print(f"Loaded {len(self.data_list)} samples for {split} (fold {fold_idx})")

        if self.split in ['val', 'test'] and self.validation_mode == 'retrieval':
            query_count = sum(1 for item in self.data_list if item.get('is_query', False))
            gallery_count = sum(1 for item in self.data_list if not item.get('is_query', True))
            print(f"Validation set contains {query_count} query images and {gallery_count} gallery images")
    
    def _get_all_classes(self) -> List[str]:
        """Get all class names from directory structure"""
        classes = set()
        
        for data_dir in [self.data_root / 'query', self.data_root / 'gallery']:
            if data_dir.exists():
                for class_dir in data_dir.iterdir():
                    if class_dir.is_dir():
                        classes.add(class_dir.name)
        
        return sorted(list(classes))
    
    def _load_paired_data(self) -> List[Dict[str, Any]]:
        """Load paired sketch-natural image data"""
        paired_data = []
        
        query_dir = self.data_root / 'query'
        gallery_dir = self.data_root / 'gallery'
        
        if not query_dir.exists() or not gallery_dir.exists():
            raise ValueError(f"Query or gallery directory not found in {self.data_root}")
        
        for class_name in self.classes:
            query_class_dir = query_dir / class_name
            gallery_class_dir = gallery_dir / class_name
            
            if not query_class_dir.exists() or not gallery_class_dir.exists():
                continue
            
            sketch_files = list(query_class_dir.glob('*.jpg')) + list(query_class_dir.glob('*.png'))
            natural_files = list(gallery_class_dir.glob('*.jpg')) + list(gallery_class_dir.glob('*.png'))
            
            if not sketch_files or not natural_files:
                continue
            
            if self.pairing_strategy == 'balanced':
                min_samples = min(len(sketch_files), len(natural_files))

                for i in range(min_samples):
                    sketch_file = sketch_files[i % len(sketch_files)]
                    natural_file = natural_files[i % len(natural_files)]
                    paired_data.append({
                        'sketch_path': str(sketch_file),
                        'natural_path': str(natural_file),
                        'class_name': class_name,
                        'class_idx': self.class_to_idx[class_name]
                    })

                print(f"Class {class_name}: Created {min_samples} balanced pairs")

            elif self.pairing_strategy == 'full':
                for sketch_file in sketch_files:
                    for natural_file in natural_files:
                        paired_data.append({
                            'sketch_path': str(sketch_file),
                            'natural_path': str(natural_file),
                            'class_name': class_name,
                            'class_idx': self.class_to_idx[class_name]
                        })

                print(f"Class {class_name}: Created {len(sketch_files)}×{len(natural_files)}={len(sketch_files)*len(natural_files)} full pairs")

            else:  # 'limited' strategy
                max_pairs_per_class = 1000  # Limit to prevent sample explosion
                sketch_files_subset = sketch_files[:max_pairs_per_class]
                natural_files_subset = natural_files[:max_pairs_per_class]

                for i in range(min(len(sketch_files_subset), len(natural_files_subset))):
                    sketch_file = sketch_files_subset[i]
                    natural_file = natural_files_subset[i]
                    paired_data.append({
                        'sketch_path': str(sketch_file),
                        'natural_path': str(natural_file),
                        'class_name': class_name,
                        'class_idx': self.class_to_idx[class_name]
                    })

                print(f"Class {class_name}: Created {min(len(sketch_files_subset), len(natural_files_subset))} limited pairs")
        
        return paired_data
    
    def _split_data_for_fold(self) -> List[Dict[str, Any]]:
        """Split data for leave-one-out cross-validation (class-wise split)"""
        if self.total_folds == 1:
            return self.paired_data
        
        class_data = defaultdict(list)
        for item in self.paired_data:
            class_data[item['class_name']].append(item)
        
        sorted_classes = sorted(class_data.keys())
        
        if len(sorted_classes) != 8:
            print(f"Warning: Expected 8 classes for leave-one-out, but found {len(sorted_classes)}")
        
        split_data = []
        
        if self.split == 'train':
            for i, class_name in enumerate(sorted_classes):
                if i != self.fold_idx:  # Exclude test class
                    split_data.extend(class_data[class_name])
        
        elif self.split in ['val', 'test']:
            if self.validation_mode == 'retrieval':

                if self.fold_idx < len(sorted_classes):
                    test_class = sorted_classes[self.fold_idx]
                    query_dir = self.data_root / 'query'
                    gallery_dir = self.data_root / 'gallery'

                    query_items = []
                    query_class_dir = query_dir / test_class
                    if query_class_dir.exists():
                        sketch_files = list(query_class_dir.glob('*.png')) + list(query_class_dir.glob('*.jpg'))
                        print(f"正在加载查询图像: 类别 '{test_class}' 的 {len(sketch_files)} 张草图...")

                        for i, sketch_file in enumerate(sketch_files):
                            if i % 200 == 0:  # 每200张显示一次进度
                                print(f"  查询图像加载进度: {i+1}/{len(sketch_files)}")

                            query_items.append({
                                'sketch_path': str(sketch_file),
                                'natural_path': str(sketch_file),  # 占位，实际不使用
                                'class_name': test_class,
                                'class_idx': self.class_to_idx[test_class],
                                'is_query': True,
                                'role': 'query'
                            })

                    gallery_items = []
                    print(f"正在加载检索库: 所有类别的自然图像...")

                    total_gallery_files = 0
                    for class_name in sorted_classes:
                        gallery_class_dir = gallery_dir / class_name
                        if gallery_class_dir.exists():
                            natural_files = list(gallery_class_dir.glob('*.jpg')) + list(gallery_class_dir.glob('*.png'))

                            for natural_file in natural_files:
                                gallery_items.append({
                                    'sketch_path': str(natural_file),  # 占位，实际不使用
                                    'natural_path': str(natural_file),
                                    'class_name': class_name,
                                    'class_idx': self.class_to_idx[class_name],
                                    'is_query': False,
                                    'role': 'gallery'
                                })
                                total_gallery_files += 1

                            print(f"  类别 '{class_name}': {len(natural_files)} 张自然图像")

                    split_data.extend(query_items)
                    split_data.extend(gallery_items)

                    print(f"\n检索验证集配置完成:")
                    print(f"  查询图像 (query): 类别 '{test_class}' 的 {len(query_items)} 张草图")
                    print(f"  检索库 (gallery): 所有 {len(sorted_classes)} 个类别的 {len(gallery_items)} 张自然图像")
                    print(f"  总样本数: {len(split_data)} (用于特征提取)")
                    print(f"  数据加载完成，开始训练...")

            else:
                if self.fold_idx < len(sorted_classes):
                    test_class = sorted_classes[self.fold_idx]
                    split_data.extend(class_data[test_class])
                    print(f"标准验证集配置: 使用类别 '{test_class}' 的 {len(split_data)} 个样本")
        
        return split_data

    def _load_validation_data_directly(self) -> List[Dict[str, Any]]:
        """直接加载验证数据，避免配对数据的复杂性"""
        if self.validation_mode != 'retrieval':
            return []

        if self.fold_idx >= len(self.classes):
            return []

        test_class = self.classes[self.fold_idx]
        query_dir = self.data_root / 'query'
        gallery_dir = self.data_root / 'gallery'

        data_list = []

        query_class_dir = query_dir / test_class
        if query_class_dir.exists():
            sketch_files = list(query_class_dir.glob('*.png')) + list(query_class_dir.glob('*.jpg'))
            print(f"直接加载查询图像: 类别 '{test_class}' 的 {len(sketch_files)} 张草图")

            for sketch_file in sketch_files:
                data_list.append({
                    'sketch_path': str(sketch_file),
                    'natural_path': str(sketch_file),  # 占位
                    'class_name': test_class,
                    'class_idx': self.class_to_idx[test_class],
                    'is_query': True,
                    'role': 'query'
                })

        print(f"直接加载检索库: 所有类别的自然图像")
        for class_name in self.classes:
            gallery_class_dir = gallery_dir / class_name
            if gallery_class_dir.exists():
                natural_files = list(gallery_class_dir.glob('*.jpg')) + list(gallery_class_dir.glob('*.png'))

                for natural_file in natural_files:
                    data_list.append({
                        'sketch_path': str(natural_file),  # 占位
                        'natural_path': str(natural_file),
                        'class_name': class_name,
                        'class_idx': self.class_to_idx[class_name],
                        'is_query': False,
                        'role': 'gallery'
                    })

        print(f"验证集直接加载完成: {len(data_list)} 个样本")
        return data_list

    def __len__(self) -> int:
        return len(self.data_list)
    
    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Get paired sketch-natural sample"""
        item = self.data_list[idx]

        try:
            sketch_image = Image.open(item['sketch_path']).convert('RGB')
        except Exception as e:
            print(f"Failed to load sketch image: {item['sketch_path']}, error: {e}")
            sketch_image = Image.new('RGB', (self.image_size, self.image_size), (255, 255, 255))

        try:
            natural_image = Image.open(item['natural_path']).convert('RGB')
        except Exception as e:
            print(f"Failed to load natural image: {item['natural_path']}, error: {e}")
            natural_image = Image.new('RGB', (self.image_size, self.image_size), (255, 255, 255))

        if self.sketch_transform:
            sketch_image = self.sketch_transform(sketch_image)

        if self.natural_transform:
            natural_image = self.natural_transform(natural_image)

        data_dict = {
            'sketch': sketch_image,
            'natural': natural_image
        }

        if 'is_query' in item:
            data_dict['is_query'] = item['is_query']
            data_dict['role'] = item.get('role', 'unknown')

        targets = torch.tensor(item['class_idx'], dtype=torch.long)

        return data_dict, targets
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get class distribution statistics"""
        distribution = defaultdict(int)
        
        for item in self.data_list:
            distribution[item['class_name']] += 1
        
        return dict(distribution)
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """Get dataset information"""
        return {
            'num_classes': self.num_classes,
            'num_samples': len(self.data_list),
            'classes': self.classes,
            'split': self.split,
            'fold_idx': self.fold_idx,
            'total_folds': self.total_folds,
            'class_distribution': self.get_class_distribution()
        }