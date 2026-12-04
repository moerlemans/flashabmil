from .params import MAX_WIDTH, UnsupportedConfig
from .reference import ABMILEncoder, GatedAttention, abmil_functional, build_mlp

__all__ = ["ABMILEncoder", "GatedAttention", "abmil_functional", "build_mlp",
           "FlashABMILEncoder", "MAX_WIDTH", "UnsupportedConfig"]


def __getattr__(name):  # import Triton lazily so the reference works without it
    if name == "FlashABMILEncoder":
        from .module import FlashABMILEncoder
        return FlashABMILEncoder
    raise AttributeError(name)
