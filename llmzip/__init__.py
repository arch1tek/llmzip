"""Lossless text compression with a small pretrained language model."""
from .codec import MODES, compress, decompress, mode_of

__all__ = ["compress", "decompress", "mode_of", "MODES"]
__version__ = "0.1.0"
