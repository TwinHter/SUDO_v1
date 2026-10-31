"""Embedded in maintained notebooks; Kaggle does not need this helper file."""


def configure_reproducibility(seed):
    import os
    import random
    import platform
    import importlib.metadata
    import numpy as np
    import torch

    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('SEED must be an integer in [0, 2**32).')
    # PYTHONHASHSEED takes effect at interpreter start in all spawned workers.
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # Quantized kernels may lack deterministic implementations: surface warnings,
    # rather than silently claiming bitwise determinism or breaking all NF4 runs.
    torch.use_deterministic_algorithms(True, warn_only=True)
    packages = {}
    for name in ('numpy', 'torch', 'transformers', 'accelerate', 'peft', 'bitsandbytes', 'scipy'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'policy': 'seed_cpu_cuda_deterministic_warn_v1', 'seed': seed,
            'python': platform.python_version(), 'packages': packages,
            'cuda_version': torch.version.cuda,
            'cudnn_version': torch.backends.cudnn.version(),
            'deterministic_algorithms': True, 'deterministic_warn_only': True,
            'cudnn_benchmark': False, 'tf32': False,
            'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
            'hash_seed_applies_on_next_interpreter_start': True,
            'bitwise_across_hardware_or_versions_guaranteed': False}
