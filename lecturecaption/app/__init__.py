try:
    import torch  # noqa: F401
except ImportError:
    pass  # tanpa torch: pastikan cuBLAS/cuDNN CUDA 12 tersedia di PATH
