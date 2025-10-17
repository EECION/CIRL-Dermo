#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIRL Trainer Training Tools
Provides core functions for training loops, validation, metric calculation, etc.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional, Any, Callable
from collections import defaultdict
import logging
from datetime import datetime

class MetricsCalculator:
    """
    Evaluation Metrics Calculator for Zero-Shot Sketch-Based Image Retrieval (ZS-SBIR)
    
    Implements core metrics:
    - mAP@all: mean Average Precision over all retrieved samples
    - Prec@100: Precision at top 100 retrieved samples
    - Top1: Top-1 accuracy (nearest neighbor classification)
    - ACC: Classification accuracy
    """
    
    def __init__(self):
        self.reset()
        
    def reset(self):
        """Reset all metrics"""
        self.sketch_features = []  # Sketch features for retrieval
        self.natural_features = []  # Natural image features for gallery
        self.sketch_targets = []   # Sketch labels
        self.natural_targets = []  # Natural image labels
        self.predictions = []      # Classification predictions
        self.targets = []          # Classification targets
        
    def update(self, predictions: torch.Tensor = None, targets: torch.Tensor = None, 
               sketch_features: torch.Tensor = None, natural_features: torch.Tensor = None,
               sketch_targets: torch.Tensor = None, natural_targets: torch.Tensor = None):
        """
        Update metric data
        
        Args:
            predictions: Classification predictions (logits)
            targets: Classification targets
            sketch_features: Sketch feature vectors for retrieval
            natural_features: Natural image feature vectors for gallery
            sketch_targets: Sketch labels for retrieval evaluation
            natural_targets: Natural image labels for gallery
        """
        if predictions is not None:
            self.predictions.append(predictions.detach().cpu())
        if targets is not None:
            self.targets.append(targets.detach().cpu())
        if sketch_features is not None:
            self.sketch_features.append(sketch_features.detach().cpu())
        if natural_features is not None:
            self.natural_features.append(natural_features.detach().cpu())
        if sketch_targets is not None:
            self.sketch_targets.append(sketch_targets.detach().cpu())
        if natural_targets is not None:
            self.natural_targets.append(natural_targets.detach().cpu())
            
    def compute_map_all(self) -> float:
        """
        Compute mean Average Precision over all retrieved samples (mAP@all)
        
        For ZS-SBIR task: use sketch features as queries and natural image features as gallery
        
        Returns:
            mAP@all value
        """
        if not self.sketch_features or not self.natural_features:
            return 0.0
            
        sketch_features = torch.cat(self.sketch_features, dim=0)  # [N_sketch, D]
        natural_features = torch.cat(self.natural_features, dim=0)  # [N_natural, D]
        sketch_targets = torch.cat(self.sketch_targets, dim=0)  # [N_sketch]
        natural_targets = torch.cat(self.natural_targets, dim=0)  # [N_natural]
        
        sketch_features = F.normalize(sketch_features, p=2, dim=1)
        natural_features = F.normalize(natural_features, p=2, dim=1)
        
        similarity_matrix = torch.mm(sketch_features, natural_features.t())  # [N_sketch, N_natural]
        
        map_scores = []
        for i in range(len(sketch_targets)):
            scores = similarity_matrix[i]  # [N_natural]
            
            sorted_indices = torch.argsort(scores, descending=True)
                
            query_label = sketch_targets[i]
            retrieved_labels = natural_targets[sorted_indices]
            
            relevant = (retrieved_labels == query_label).float()
            
            if relevant.sum() == 0:
                continue
                
            cumsum_relevant = torch.cumsum(relevant, dim=0)
            precision_at_k = cumsum_relevant / torch.arange(1, len(relevant) + 1, dtype=torch.float)
            
            ap = (precision_at_k * relevant).sum() / relevant.sum()
            map_scores.append(ap.item())
            
        return sum(map_scores) / len(map_scores) if map_scores else 0.0
            
    def compute_precision_at_k(self, k: int = 100) -> float:
        """
        Compute Precision@K for ZS-SBIR task
        
        Args:
            k: Top-k for precision calculation (default: 100)
            
        Returns:
            Precision@K value
        """
        if not self.sketch_features or not self.natural_features:
            return 0.0
            
        sketch_features = torch.cat(self.sketch_features, dim=0)  # [N_sketch, D]
        natural_features = torch.cat(self.natural_features, dim=0)  # [N_natural, D]
        sketch_targets = torch.cat(self.sketch_targets, dim=0)  # [N_sketch]
        natural_targets = torch.cat(self.natural_targets, dim=0)  # [N_natural]
        
        sketch_features = F.normalize(sketch_features, p=2, dim=1)
        natural_features = F.normalize(natural_features, p=2, dim=1)
        
        similarity_matrix = torch.mm(sketch_features, natural_features.t())  # [N_sketch, N_natural]
        
        precision_scores = []
        for i in range(len(sketch_targets)):
            scores = similarity_matrix[i]  # [N_natural]
            
            top_k_indices = torch.topk(scores, k=min(k, len(scores)), largest=True)[1]
            
            query_label = sketch_targets[i]
            retrieved_labels = natural_targets[top_k_indices]
            
            relevant = (retrieved_labels == query_label).float()
            precision = relevant.sum() / len(retrieved_labels)
            precision_scores.append(precision.item())
            
        return sum(precision_scores) / len(precision_scores) if precision_scores else 0.0
            
    def compute_top1_accuracy(self) -> float:
        """
        Compute Top-1 accuracy for ZS-SBIR task
        
        Uses nearest neighbor classification: for each sketch, find the most similar natural image
        and check if they belong to the same class.
        
        Returns:
            Top-1 accuracy
        """
        if not self.sketch_features or not self.natural_features:
            return 0.0
            
        sketch_features = torch.cat(self.sketch_features, dim=0)  # [N_sketch, D]
        natural_features = torch.cat(self.natural_features, dim=0)  # [N_natural, D]
        sketch_targets = torch.cat(self.sketch_targets, dim=0)  # [N_sketch]
        natural_targets = torch.cat(self.natural_targets, dim=0)  # [N_natural]
        
        sketch_features = F.normalize(sketch_features, p=2, dim=1)
        natural_features = F.normalize(natural_features, p=2, dim=1)
        
        similarity_matrix = torch.mm(sketch_features, natural_features.t())  # [N_sketch, N_natural]
        
        _, nearest_indices = torch.max(similarity_matrix, dim=1)  # [N_sketch]
        predicted_labels = natural_targets[nearest_indices]  # [N_sketch]
        
        correct = (predicted_labels == sketch_targets).float()
        return correct.mean().item()
    
    def compute_accuracy(self) -> float:
        """
        Compute classification accuracy
        
        For standard classification predictions (logits)
        
        Returns:
            Classification accuracy
        """
        if not self.predictions or not self.targets:
            return 0.0
            
        all_predictions = torch.cat(self.predictions, dim=0)
        all_targets = torch.cat(self.targets, dim=0)
        
        if all_predictions.dim() == 2 and all_predictions.size(1) > 1:
            predicted_labels = torch.argmax(all_predictions, dim=1)
        else:
            predicted_labels = (all_predictions > 0.5).long().squeeze()
            
        correct = (predicted_labels == all_targets).float()
        return correct.mean().item()
    
    def get_all_metrics(self) -> dict:
        """
        Compute all metrics for ZS-SBIR evaluation
        
        Returns:
            Dictionary containing all computed metrics
        """
        metrics = {}
        
        if self.sketch_features and self.natural_features:
            metrics['mAP@all'] = self.compute_map_all()
            metrics['Prec@100'] = self.compute_precision_at_k(100)
            metrics['Top1'] = self.compute_top1_accuracy()
        
        if self.predictions and self.targets:
            metrics['ACC'] = self.compute_accuracy()
            
        return metrics
             
class TrainingUtils:
    """
    Training Utilities Class
    """
    
    def __init__(self, device: str = None):
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.logger = self._setup_logger()
        
    def _setup_logger(self) -> logging.Logger:
        """
        Setup logger
        
        Returns:
            Logger
        """
        logger = logging.getLogger('CIRL_Training')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(formatter)
            
            logger.addHandler(console_handler)
            
        return logger
        
    def train_epoch(self, model: nn.Module, dataloader: DataLoader, 
                   criterion: nn.Module, optimizer: torch.optim.Optimizer,
                   epoch: int, total_epochs: int,
                   progress_callback: Callable = None,
                   log_interval: int = 10) -> Dict[str, float]:
        """
        Train one epoch
        """
        model.train()
        
        if hasattr(dataloader, '__len__') and len(dataloader) == 0:
            self.logger.warning("Train dataloader is empty, skipping epoch.")
            return {
                'loss': 0.0,
                'epoch_time': 0.0,
                'avg_batch_time': 0.0,
                'samples_per_sec': 0.0
            }
        
        running_loss = 0.0
        running_losses = defaultdict(float)  # For storing various sub-losses
        total_samples = 0
        batch_times = []
        
        start_time = time.time()
        
        for batch_idx, batch_data in enumerate(dataloader):
            batch_start_time = time.time()
            
            if isinstance(batch_data, (list, tuple)):
                if len(batch_data) == 3:  # (data, target, metadata)
                    data, targets, _ = batch_data
                else:  # (data, target)
                    data, targets = batch_data
            else:
                data, targets = batch_data, None
                
            data = data.to(self.device)
            if targets is not None:
                targets = targets.to(self.device)
                
            optimizer.zero_grad()
            
            outputs = model(data)
            
            if isinstance(criterion, dict):  # Multiple loss functions
                total_loss = 0
                loss_dict = {}
                
                for loss_name, loss_fn in criterion.items():
                    if loss_name == 'total':
                        continue
                    loss_value = loss_fn(outputs, targets)
                    loss_dict[loss_name] = loss_value
                    total_loss += loss_value
                    running_losses[loss_name] += loss_value.item() * data.size(0)
                    
                loss = total_loss
                running_losses['total'] += total_loss.item() * data.size(0)
            else:  # Single loss function
                loss = criterion(outputs, targets)
                running_losses['total'] += loss.item() * data.size(0)
                
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item() * data.size(0)
            total_samples += data.size(0)
            
            batch_time = time.time() - batch_start_time
            batch_times.append(batch_time)
            
            if batch_idx % log_interval == 0:
                avg_loss = running_loss / total_samples
                avg_batch_time = np.mean(batch_times[-log_interval:])
                
                self.logger.info(
                    f'Epoch: {epoch}/{total_epochs} [{batch_idx}/{len(dataloader)}] '
                    f'Loss: {avg_loss:.6f} Time: {avg_batch_time:.3f}s/batch'
                )
                
            if progress_callback:
                progress = (batch_idx + 1) / len(dataloader)
                progress_callback({
                    'epoch': epoch,
                    'batch': batch_idx + 1,
                    'total_batches': len(dataloader),
                    'progress': progress,
                    'loss': loss.item(),
                    'avg_loss': running_loss / total_samples,
                    'batch_time': batch_time
                })
                
        epoch_time = time.time() - start_time
        avg_loss = running_loss / total_samples
        
        metrics = {
            'loss': avg_loss,
            'epoch_time': epoch_time,
            'avg_batch_time': np.mean(batch_times),
            'samples_per_sec': total_samples / epoch_time
        }
        
        for loss_name, loss_value in running_losses.items():
            metrics[f'{loss_name}_loss'] = loss_value / total_samples
            
        return metrics
        
    def validate_epoch(self, model: nn.Module, dataloader: DataLoader,
                      criterion: nn.Module = None, 
                      compute_metrics: bool = True) -> Dict[str, float]:
        """
        Validate one epoch
        """
        model.eval()
        
        if hasattr(dataloader, '__len__') and len(dataloader) == 0:
            self.logger.warning("Validation dataloader is empty, skipping epoch.")
            metrics = {
                'val_time': 0.0,
                'samples_per_sec': 0.0
            }
            if criterion is not None:
                metrics['val_loss'] = 0.0
            if compute_metrics:
                metrics.update({
                    'val_map': 0.0,
                    'val_prec_100': 0.0,
                    'val_top1': 0.0
                })
            return metrics
        
        running_loss = 0.0
        total_samples = 0
        metrics_calculator = MetricsCalculator()
        
        start_time = time.time()
        
        with torch.no_grad():
            for batch_data in dataloader:
                if isinstance(batch_data, (list, tuple)):
                    if len(batch_data) == 3:
                        data, targets, _ = batch_data
                    else:
                        data, targets = batch_data
                else:
                    data, targets = batch_data, None
                    
                data = data.to(self.device)
                if targets is not None:
                    targets = targets.to(self.device)
                    
                outputs = model(data)
                
                if criterion is not None and targets is not None:
                    if isinstance(criterion, dict):
                        total_loss = 0
                        for loss_name, loss_fn in criterion.items():
                            if loss_name == 'total':
                                continue
                            total_loss += loss_fn(outputs, targets)
                        loss = total_loss
                    else:
                        loss = criterion(outputs, targets)
                        
                    running_loss += loss.item() * data.size(0)
                    
                if compute_metrics and targets is not None:
                    if isinstance(outputs, dict):
                        features = outputs.get('features', outputs.get('embeddings', None))
                        if features is not None:
                            metrics_calculator.update(features, targets, features)
                    else:
                        metrics_calculator.update(outputs, targets, outputs)
                        
                total_samples += data.size(0)
                
        val_time = time.time() - start_time
        metrics = {
            'val_time': val_time,
            'samples_per_sec': total_samples / val_time if val_time > 0 else 0
        }
        
        if criterion is not None and total_samples > 0:
            metrics['val_loss'] = running_loss / total_samples
            
        if compute_metrics:
                metrics.update({
                    'val_map': metrics_calculator.compute_map_all(),
                    'val_prec_100': metrics_calculator.compute_precision_at_k(100),
                    'val_top1': metrics_calculator.compute_top1_accuracy()
                })
            
        return metrics
        
    def train_model(self, model: nn.Module, train_loader: DataLoader,
                   val_loader: DataLoader, criterion: nn.Module,
                   optimizer: torch.optim.Optimizer, 
                   scheduler: torch.optim.lr_scheduler._LRScheduler = None,
                   num_epochs: int = 100, save_dir: str = None,
                   save_interval: int = 10, val_interval: int = 1,
                   early_stopping_patience: int = None,
                   progress_callback: Callable = None,
                   checkpoint_callback: Callable = None) -> Dict[str, List[float]]:
        """
        Complete model training process
        
        Args:
            model: Model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            num_epochs: Number of training epochs
            save_dir: Save directory
            save_interval: Save interval
            val_interval: Validation interval
            early_stopping_patience: Early stopping patience
            progress_callback: Progress callback
            checkpoint_callback: Checkpoint callback
            
        Returns:
            Training history dictionary
        """
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_map': [],
            'val_prec_100': [],
            'val_top1': [],
            'learning_rates': [],
            'epoch_times': []
        }
        
        best_val_map = 0.0
        patience_counter = 0
        best_model_state = None
        
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Training samples: {len(train_loader.dataset)}")
        self.logger.info(f"Validation samples: {len(val_loader.dataset)}")
        
        for epoch in range(1, num_epochs + 1):
            epoch_start_time = time.time()
            
            train_metrics = self.train_epoch(
                model, train_loader, criterion, optimizer, 
                epoch, num_epochs, progress_callback
            )
            
            history['train_loss'].append(train_metrics['loss'])
            history['epoch_times'].append(train_metrics['epoch_time'])
            
            current_lr = optimizer.param_groups[0]['lr']
            history['learning_rates'].append(current_lr)
            
            val_metrics = {}
            if epoch % val_interval == 0:
                val_metrics = self.validate_epoch(model, val_loader, criterion)
                
                history['val_loss'].append(val_metrics.get('val_loss', 0.0))
                history['val_map'].append(val_metrics.get('val_map', 0.0))
                history['val_prec_100'].append(val_metrics.get('val_prec_100', 0.0))
                history['val_top1'].append(val_metrics.get('val_top1', 0.0))
                
                current_val_map = val_metrics.get('val_map', 0.0)
                if current_val_map > best_val_map:
                    best_val_map = current_val_map
                    best_model_state = model.state_dict().copy()
                    patience_counter = 0
                    
                    if save_dir:
                        best_model_path = os.path.join(save_dir, 'best_model.pth')
                        torch.save({
                            'epoch': epoch,
                            'model_state_dict': best_model_state,
                            'optimizer_state_dict': optimizer.state_dict(),
                            'val_map': best_val_map,
                            'history': history
                        }, best_model_path)
                        
                elif early_stopping_patience is not None:
                    patience_counter += 1
                    
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics.get('val_loss', train_metrics['loss']))
                else:
                    scheduler.step()
                    
            if save_dir and epoch % save_interval == 0:
                checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                    'history': history
                }, checkpoint_path)
                
            if checkpoint_callback:
                checkpoint_callback({
                    'epoch': epoch,
                    'train_metrics': train_metrics,
                    'val_metrics': val_metrics,
                    'history': history,
                    'best_val_map': best_val_map
                })
                
            epoch_time = time.time() - epoch_start_time
            log_msg = f"Epoch {epoch}/{num_epochs} - "
            log_msg += f"Train Loss: {train_metrics['loss']:.6f} - "
            log_msg += f"LR: {current_lr:.2e} - "
            log_msg += f"Time: {epoch_time:.2f}s"
            
            if val_metrics:
                log_msg += f" - Val Loss: {val_metrics.get('val_loss', 0):.6f}"
                log_msg += f" - Val mAP: {val_metrics.get('val_map', 0):.4f}"
                log_msg += f" - Val Prec@100: {val_metrics.get('val_prec_100', 0):.4f}"
                
            self.logger.info(log_msg)
            
            if early_stopping_patience is not None and patience_counter >= early_stopping_patience:
                self.logger.info(f"Early stopping triggered, stopping training at epoch {epoch}")
                break
                
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            self.logger.info(f"Restored best model, validation mAP: {best_val_map:.4f}")
            
        return history
        
    def compute_class_weights(self, targets: List[int], num_classes: int) -> torch.Tensor:
        """
        Calculate class weights (for handling class imbalance)
        
        Args:
            targets: Target label list
            num_classes: Number of classes
            
        Returns:
            Class weight tensor
        """
        class_counts = torch.zeros(num_classes)
        for target in targets:
            class_counts[target] += 1
            
        total_samples = len(targets)
        class_weights = total_samples / (num_classes * class_counts)
        
        class_weights[class_counts == 0] = 0
        
        return class_weights
        
    def save_training_log(self, history: Dict[str, List[float]], 
                         log_path: str, config: Dict[str, Any] = None):
        """
        Save training log
        
        Args:
            history: Training history
            log_path: Log save path
            config: Training configuration
        """
        import json
        
        log_data = {
            'timestamp': datetime.now().isoformat(),
            'history': history,
            'config': config or {},
            'final_metrics': {
                'best_val_map': max(history.get('val_map', [0])),
                'final_train_loss': history.get('train_loss', [0])[-1] if history.get('train_loss') else 0,
                'total_epochs': len(history.get('train_loss', [])),
                'total_training_time': sum(history.get('epoch_times', []))
            }
        }
        
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
            
if __name__ == "__main__":
    training_utils = TrainingUtils()
    
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 5)
            
        def forward(self, x):
            return self.fc(x)
            
    model = SimpleModel()
    
    test_data = torch.randn(100, 10)
    test_targets = torch.randint(0, 5, (100,))
    test_dataset = torch.utils.data.TensorDataset(test_data, test_targets)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=16)
    
    criterion = nn.CrossEntropyLoss()
    val_metrics = training_utils.validate_epoch(model, test_loader, criterion)
    
    print("Validation metrics:")
    for key, value in val_metrics.items():
        print(f"{key}: {value:.4f}")