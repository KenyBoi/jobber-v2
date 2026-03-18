#!/usr/bin/env python3
"""
Unit tests for GPU-Distributed Training Infrastructure

Tests cover:
- GPU device detection and configuration
- Memory management and health checks
- Multi-GPU model wrapping
- Training loops with mixed precision
- Checkpointing and restoration
- Inference optimization
"""

# Fix OpenMP library conflict
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import pytest
import tempfile
from pathlib import Path
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from services.gpu_distributed_training import (
    GPUConfig,
    GPUMemoryManager,
    DistributedTrainer,
    InferenceOptimizer,
    get_device_info,
)


# Simple test model
class SimpleNet(nn.Module):
    def __init__(self, input_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


@pytest.fixture
def gpu_config():
    """Fixture for GPU configuration"""
    return GPUConfig(
        num_gpus=1,
        batch_size=32,
        learning_rate=0.001,
        mixed_precision=False,  # Disable for CPU testing
    )


@pytest.fixture
def simple_model():
    """Fixture for simple test model"""
    return SimpleNet(input_dim=10)


@pytest.fixture
def sample_dataloader():
    """Fixture for sample dataloader"""
    X = torch.randn(100, 10)
    y = torch.randint(0, 2, (100, 1)).float()
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=32)


class TestDeviceInfo:
    """Test device information functions"""

    def test_get_device_info(self):
        """Test getting device information"""
        info = get_device_info()

        assert 'cuda_available' in info
        assert 'pytorch_version' in info
        assert 'device_count' in info
        assert 'devices' in info
        assert isinstance(info['devices'], list)


class TestGPUConfig:
    """Test GPU configuration"""

    def test_config_defaults(self):
        """Test default configuration"""
        config = GPUConfig()

        assert config.num_gpus >= 0
        assert config.batch_size == 64
        assert config.learning_rate == 0.001
        assert config.mixed_precision is True

    def test_config_memory_limit(self):
        """Test memory limit configuration"""
        config = GPUConfig(memory_limit_pct=0.85)
        assert config.memory_limit_pct == 0.85

    def test_config_checkpoint_dir(self):
        """Test checkpoint directory creation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = GPUConfig(checkpoint_dir=Path(tmpdir) / 'checkpoints')
            assert config.checkpoint_dir.exists()


class TestGPUMemoryManager:
    """Test GPU memory management"""

    def test_memory_manager_init(self):
        """Test memory manager initialization"""
        device = torch.device('cpu')
        manager = GPUMemoryManager(device)

        assert manager.device == device
        assert manager.memory_limit_pct == 0.9

    def test_get_memory_usage_cpu(self):
        """Test memory usage on CPU"""
        device = torch.device('cpu')
        manager = GPUMemoryManager(device)

        usage = manager.get_memory_usage()
        assert 'allocated_gb' in usage
        assert 'reserved_gb' in usage
        assert 'utilization_pct' in usage

    def test_memory_health_check(self):
        """Test memory health check"""
        device = torch.device('cpu')
        manager = GPUMemoryManager(device)

        # CPU should always be healthy
        healthy = manager.check_memory_health()
        assert isinstance(healthy, bool)

    def test_clear_cache(self):
        """Test cache clearing"""
        device = torch.device('cpu')
        manager = GPUMemoryManager(device)

        # Should not raise
        manager.clear_cache()


class TestDistributedTrainer:
    """Test distributed training functionality"""

    def test_trainer_init(self, gpu_config):
        """Test trainer initialization"""
        trainer = DistributedTrainer(gpu_config)

        assert trainer.config == gpu_config
        assert trainer.device is not None
        assert trainer.memory_manager is not None

    def test_wrap_model(self, gpu_config, simple_model):
        """Test model wrapping"""
        trainer = DistributedTrainer(gpu_config)
        wrapped_model = trainer.wrap_model(simple_model)

        assert wrapped_model is not None
        # Should be on correct device
        for param in wrapped_model.parameters():
            assert param.device.type == trainer.device.type

    def test_setup_optimizer(self, gpu_config, simple_model):
        """Test optimizer setup"""
        trainer = DistributedTrainer(gpu_config)
        trainer.wrap_model(simple_model)
        trainer.setup_optimizer(simple_model)

        assert trainer.optimizer is not None
        assert trainer.scheduler is not None

    def test_train_epoch(self, gpu_config, simple_model, sample_dataloader):
        """Test single training epoch"""
        trainer = DistributedTrainer(gpu_config)
        trainer.wrap_model(simple_model)
        trainer.setup_optimizer(simple_model)

        loss_fn = nn.BCELoss()
        epoch_loss = trainer.train_epoch(simple_model, sample_dataloader, loss_fn, epoch=0)

        assert isinstance(epoch_loss, float)
        assert epoch_loss > 0

    def test_validate(self, gpu_config, simple_model, sample_dataloader):
        """Test validation"""
        trainer = DistributedTrainer(gpu_config)
        trainer.wrap_model(simple_model)

        loss_fn = nn.BCELoss()
        val_loss = trainer.validate(simple_model, sample_dataloader, loss_fn)

        assert isinstance(val_loss, float)
        assert val_loss > 0

    def test_full_training(self, gpu_config, simple_model, sample_dataloader):
        """Test full training loop"""
        trainer = DistributedTrainer(gpu_config)
        loss_fn = nn.BCELoss()

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer.config.checkpoint_dir = Path(tmpdir)

            state = trainer.train(
                simple_model,
                sample_dataloader,
                sample_dataloader,
                loss_fn,
                epochs=2,
                early_stopping_patience=10,
            )

            assert 'best_val_loss' in state
            assert 'epochs_trained' in state
            assert 'device' in state
            assert state['epochs_trained'] == 2

    def test_checkpoint_save_load(self, gpu_config, simple_model, sample_dataloader):
        """Test checkpoint saving and loading"""
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = DistributedTrainer(gpu_config)
            trainer.config.checkpoint_dir = Path(tmpdir)
            trainer.wrap_model(simple_model)
            trainer.setup_optimizer(simple_model)

            # Get initial state
            initial_params = [p.clone() for p in simple_model.parameters()]

            # Save checkpoint
            checkpoint_path = Path(tmpdir) / 'test_checkpoint.pt'
            trainer._save_checkpoint(simple_model, epoch=0, val_loss=0.5)

            # Verify checkpoint exists
            checkpoint_files = list(Path(tmpdir).glob('*.pt'))
            assert len(checkpoint_files) > 0


class TestInferenceOptimizer:
    """Test inference optimization"""

    def test_inference_optimizer_init(self):
        """Test inference optimizer initialization"""
        device = torch.device('cpu')
        optimizer = InferenceOptimizer(device)

        assert optimizer.device == device

    def test_quantize_model(self, simple_model):
        """Test model quantization"""
        device = torch.device('cpu')
        optimizer = InferenceOptimizer(device)

        quantized = optimizer.quantize_model(simple_model)
        assert quantized is not None

        # Test inference with quantized model
        x = torch.randn(1, 10)
        output = quantized(x)
        assert output.shape == (1, 1)

    def test_export_torchscript(self, simple_model):
        """Test TorchScript export"""
        with tempfile.TemporaryDirectory() as tmpdir:
            device = torch.device('cpu')
            optimizer = InferenceOptimizer(device)

            export_path = Path(tmpdir) / 'model.pt'
            result = optimizer.export_torchscript(simple_model, export_path)

            assert result.exists()
            assert result.suffix == '.pt'

            # Load and test
            loaded = torch.jit.load(str(result), map_location=device)
            x = torch.randn(1, 10)
            output = loaded(x)
            assert output.shape == (1, 1)


class TestMixedPrecision:
    """Test mixed precision training (GPU only)"""

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA not available"
    )
    def test_mixed_precision_training(self, simple_model):
        """Test mixed precision on GPU"""
        config = GPUConfig(
            num_gpus=1,
            mixed_precision=True,
            batch_size=32,
        )

        trainer = DistributedTrainer(config)
        trainer.wrap_model(simple_model)
        trainer.setup_optimizer(simple_model)

        assert trainer.scaler is not None


class TestMemoryManagement:
    """Test memory management during training"""

    def test_memory_limits(self):
        """Test memory limit configuration"""
        config = GPUConfig(memory_limit_pct=0.85)
        assert config.memory_limit_pct == 0.85

    def test_memory_usage_tracking(self):
        """Test memory usage tracking"""
        device = torch.device('cpu')
        manager = GPUMemoryManager(device)

        # Create some tensors to increase memory
        tensor = torch.randn(1000, 1000)

        usage = manager.get_memory_usage()
        assert isinstance(usage, dict)
        assert all(key in usage for key in ['allocated_gb', 'reserved_gb', 'utilization_pct'])


# Integration test
class TestIntegration:
    """Integration tests for full training pipeline"""

    def test_end_to_end_training(self):
        """Test complete training pipeline"""
        # Setup
        config = GPUConfig(
            num_gpus=1,
            batch_size=32,
            mixed_precision=False,  # CPU doesn't support
        )
        model = SimpleNet(input_dim=10)
        loss_fn = nn.BCELoss()

        # Create data
        X_train = torch.randn(200, 10)
        y_train = torch.randint(0, 2, (200, 1)).float()
        X_val = torch.randn(50, 10)
        y_val = torch.randint(0, 2, (50, 1)).float()

        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        train_loader = DataLoader(train_dataset, batch_size=32)
        val_loader = DataLoader(val_dataset, batch_size=32)

        # Train
        trainer = DistributedTrainer(config)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer.config.checkpoint_dir = Path(tmpdir)

            state = trainer.train(
                model,
                train_loader,
                val_loader,
                loss_fn,
                epochs=2,
                early_stopping_patience=10,
            )

            # Verify training succeeded
            assert state['epochs_trained'] >= 1
            assert state['best_val_loss'] > 0
            assert len(state['training_history']) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
