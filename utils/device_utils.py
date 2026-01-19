"""
Device management utilities for CPU/GPU toggle functionality.
"""

import torch
from typing import Dict, Any, Optional, Tuple
import warnings


class DeviceManager:
    """
    Manager for handling CPU/GPU device selection.
    Provides automatic fallback from GPU to CPU.
    """

    def __init__(self, prefer_gpu: bool = True):
        """
        Initialize device manager.

        Args:
            prefer_gpu: Whether to prefer GPU when available
        """
        self.prefer_gpu = prefer_gpu
        self.device = self._get_optimal_device()
        self.device_info = self._get_device_info()

    def _get_optimal_device(self) -> torch.device:
        """Get the optimal device based on availability and preference."""
        if self.prefer_gpu and torch.cuda.is_available():
            return torch.device('cuda')
        else:
            return torch.device('cpu')

    def _get_device_info(self) -> Dict[str, Any]:
        """Get detailed device information."""
        info = {
            'device_type': str(self.device),
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        }

        if torch.cuda.is_available():
            info.update({
                'gpu_count': torch.cuda.device_count(),
                'current_gpu': torch.cuda.current_device() if self.device.type == 'cuda' else None,
                'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else None,
                'gpu_memory_total_gb': torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if torch.cuda.device_count() > 0 else None,
            })

        return info

    def move_to_device(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        Move PyTorch model to the selected device.

        Args:
            model: PyTorch model

        Returns:
            Model moved to appropriate device
        """
        return model.to(self.device)

    def move_tensor_to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Move tensor to the selected device.

        Args:
            tensor: PyTorch tensor

        Returns:
            Tensor moved to appropriate device
        """
        return tensor.to(self.device)

    def get_memory_info(self) -> Optional[Dict[str, float]]:
        """Get current GPU memory information."""
        if not torch.cuda.is_available():
            return None

        return {
            'allocated_gb': torch.cuda.memory_allocated() / (1024**3),
            'reserved_gb': torch.cuda.memory_reserved() / (1024**3),
            'max_allocated_gb': torch.cuda.max_memory_allocated() / (1024**3),
        }

    def clear_cache(self) -> None:
        """Clear GPU memory cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_optimal_batch_size(self, model_size_mb: float,
                             embedding_dim: int,
                             safety_factor: float = 0.8) -> int:
        """
        Calculate optimal batch size based on available GPU memory.

        Args:
            model_size_mb: Model size in megabytes
            embedding_dim: Embedding dimension
            safety_factor: Safety factor for memory usage

        Returns:
            Optimal batch size
        """
        if self.device.type == 'cpu':
            return 32  # Default batch size for CPU

        if not torch.cuda.is_available():
            return 32

        # Get available GPU memory
        gpu_memory_mb = self.device_info.get('gpu_memory_total_gb', 0) * 1024

        if gpu_memory_mb == 0:
            return 32

        # Estimate memory per sample (heuristic)
        # Model + embeddings + overhead
        memory_per_sample_mb = (model_size_mb + embedding_dim * 4 / (1024 * 1024) + 10)

        # Calculate batch size
        available_memory_mb = gpu_memory_mb * safety_factor
        batch_size = int(available_memory_mb / memory_per_sample_mb)

        # Clamp between reasonable values
        batch_size = max(8, min(batch_size, 512))

        return batch_size

    def __str__(self) -> str:
        """String representation of device info."""
        info = self.device_info
        lines = [
            f"Device: {info['device_type']}",
            f"CUDA Available: {info['cuda_available']}",
        ]

        if info['cuda_available']:
            lines.extend([
                f"GPU Name: {info.get('gpu_name', 'Unknown')}",
                f"GPU Memory: {info.get('gpu_memory_total_gb', 0):.2f} GB",
                f"GPU Count: {info.get('gpu_count', 0)}",
            ])

        return "\n".join(lines)


def get_device_info() -> Dict[str, Any]:
    """
    Get comprehensive device information.

    Returns:
        Dictionary with device information
    """
    # Try to get GPU info from nvidia-smi as fallback
    gpu_info = _get_nvidia_smi_info()

    # PyTorch info
    torch_info = {
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
    }

    if torch.cuda.is_available():
        torch_info.update({
            'gpu_count': torch.cuda.device_count(),
            'current_device': torch.cuda.current_device(),
        })

        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            torch_info[f'gpu_{i}'] = {
                'name': props.name,
                'total_memory_gb': props.total_memory / (1024**3),
                'multi_processor_count': props.multi_processor_count,
            }

    # Combine info
    info = {**torch_info}
    if gpu_info:
        info['nvidia_smi'] = gpu_info

    return info


def _get_nvidia_smi_info() -> Optional[Dict[str, Any]]:
    """
    Get GPU information from nvidia-smi command.

    Returns:
        Dictionary with GPU information or None if nvidia-smi not available
    """
    import subprocess
    import shutil

    if not shutil.which('nvidia-smi'):
        return None

    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            check=True
        )

        gpus = []
        for line in result.stdout.strip().split('\n'):
            if line:
                name, total, used, free, util = line.split(', ')
                gpus.append({
                    'name': name,
                    'memory_total_mb': int(total),
                    'memory_used_mb': int(used),
                    'memory_free_mb': int(free),
                    'utilization_percent': int(util)
                })

        return {'gpus': gpus}

    except Exception:
        return None


def set_compute_mode(use_gpu: bool = True) -> DeviceManager:
    """
    Set compute mode (CPU/GPU) and return device manager.

    Args:
        use_gpu: Whether to prefer GPU

    Returns:
        DeviceManager instance
    """
    return DeviceManager(prefer_gpu=use_gpu)


def check_gpu_compatibility() -> Tuple[bool, str]:
    """
    Check if GPU is properly configured.

    Returns:
        Tuple of (is_compatible, message)
    """
    if not torch.cuda.is_available():
        return False, "CUDA is not available. Please install PyTorch with CUDA support."

    try:
        # Try to allocate a small tensor
        test_tensor = torch.tensor([1.0, 2.0, 3.0]).cuda()
        _ = test_tensor * 2
        del test_tensor
        torch.cuda.empty_cache()

        return True, f"GPU is ready: {torch.cuda.get_device_name(0)}"

    except Exception as e:
        return False, f"GPU error: {str(e)}"
