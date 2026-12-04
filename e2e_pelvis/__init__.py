import torch


def configure_torch() -> None:
    """Numerical settings of the published results: deterministic cuDNN convolutions and no TF32."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
