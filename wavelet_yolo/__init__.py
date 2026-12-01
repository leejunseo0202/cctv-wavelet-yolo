from .modules import (
    DEFAULT_SPLIT_RATIO,
    WaveletFusionBlock,
    WTCBlock,
    configure,
    get_region_mask,
    get_split_ratio,
    register,
    set_channel_order,
    set_ramp,
    set_region_mask,
    set_split_ratio,
)

register()

__all__ = [
    "DEFAULT_SPLIT_RATIO",
    "WTCBlock",
    "WaveletFusionBlock",
    "configure",
    "get_region_mask",
    "get_split_ratio",
    "register",
    "set_channel_order",
    "set_ramp",
    "set_region_mask",
    "set_split_ratio",
]
