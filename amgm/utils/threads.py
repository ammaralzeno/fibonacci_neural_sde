"""Thread settings for command-line entry points."""
import torch


def configure_threads(intra_op=16, inter_op=2):
    """Set PyTorch's thread counts. Call this from a script's main block, never on import."""
    torch.set_num_threads(intra_op)
    try:
        torch.set_num_interop_threads(inter_op)
    except RuntimeError:  # PyTorch allows this once, before any parallel work
        pass
