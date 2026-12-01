"""Custom layers for the region-restricted wavelet YOLO.

WTCBlock
    Applies a 1-level Haar DWT to the *upper* part of a feature map only
    (rows ``[0, split_h)``), turns the three high-frequency sub-bands
    (LH, HL, HH) into ``C`` channels with a 3x3 conv, upsamples back to the
    input resolution and multiplies by a vertical linear ramp (1 at the top,
    0 at the split line). Rows below the split line are filled with zeros.

    Rationale: in a fixed road CCTV view, far-away (= small) objects sit in
    the upper part of the frame, so edge enhancement is only needed there.

WaveletFusionBlock
    Identity on the channel-concatenated ``[x_yolo, x_wavelet]`` tensor. It is
    kept as a separate layer only so that the YAML layer indices (and
    therefore the trained checkpoints) stay valid. The following 1x1 ``Conv``
    in the YAML does the actual fusion.

The ``split_ratio`` used by every WTCBlock is a process-wide value so that
scene-adaptive training can change it per batch (see ``wavelet_yolo.scene``).

Region mask (Phase 4)
    ``set_region_mask(mask)`` replaces the horizontal split by a 2D mask: the
    wavelet branch is computed on the whole feature map and multiplied by
    ``mask`` (B or 1, 1, H, W) in [0, 1] given at network-input resolution and
    resized to each feature map. The mask is the camera's small-object region
    found by YOLO (see ``wavelet_yolo.region_mask``). ``None`` restores the split.
"""

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward

DEFAULT_SPLIT_RATIO = 0.4
_split_ratio = DEFAULT_SPLIT_RATIO


def set_split_ratio(ratio) -> None:
    """Set the split ratio (fraction of image height, from the top) used by all WTCBlocks.

    ``ratio`` is either one float for the whole batch or a list with one float
    per image (used for validation batches that mix cameras).
    """
    global _split_ratio
    if isinstance(ratio, (list, tuple)):
        ratio = [float(r) for r in ratio]
        _split_ratio = ratio[0] if len(set(ratio)) == 1 else ratio
    else:
        _split_ratio = float(ratio)


def get_split_ratio():
    return _split_ratio


# Sub-band channel layout fed to edge_conv:
#   "train"  -> (B, C, 3, H, W).reshape(B, 3C, ...)   used by every training script
#   "legacy" -> permute(0, 2, 1, 3, 4) first         used by the original mAP/FPS script
# Only "train" matches the trained weights; "legacy" exists to reproduce the
# originally reported numbers and as a cheap probe of how much the wavelet
# branch matters (scrambling its input should hurt if the branch is used).
_channel_order = "train"


def set_channel_order(order: str) -> None:
    global _channel_order
    if order not in ("train", "legacy"):
        raise ValueError(order)
    _channel_order = order


# Vertical 1 -> 0 ramp over the wavelet region. Disable it (with split ratio
# 1.0) to get a plain full-image wavelet branch for ablations.
_use_ramp = True


def set_ramp(enabled: bool) -> None:
    global _use_ramp
    _use_ramp = bool(enabled)


_region_mask = None


def set_region_mask(mask) -> None:
    """2D mask (tensor (B or 1, 1, H, W) in [0, 1] at network-input resolution) or None."""
    global _region_mask
    _region_mask = mask


def get_region_mask():
    return _region_mask


def configure(split_ratio=None, channel_order=None, ramp=None) -> None:
    """Set several WTCBlock options at once (``None`` leaves an option unchanged).

    A split ratio of 0 disables the wavelet branch (its output becomes zeros).
    """
    if split_ratio is not None:
        set_split_ratio(split_ratio)
    if channel_order is not None:
        set_channel_order(channel_order)
    if ramp is not None:
        set_ramp(ramp)


class WTCBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.dwt = DWTForward(J=1, wave="haar")
        self.edge_conv = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
        )
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x):
        if _region_mask is not None:
            return self._forward_masked(x, _region_mask)
        ratio = _split_ratio
        if isinstance(ratio, list):
            if len(ratio) != x.shape[0]:
                raise ValueError(f"{len(ratio)} split ratios for a batch of {x.shape[0]}")
            return torch.cat([self._forward(x[i : i + 1], r) for i, r in enumerate(ratio)], dim=0)
        return self._forward(x, ratio)

    def _forward(self, x, ratio):
        B, C, H, W = x.shape
        split_h = int(round(H * min(max(ratio, 0.0), 1.0), 6))
        if split_h % 2 != 0:
            split_h += 1
        split_h = min(split_h, H)
        if split_h == 0:  # wavelet branch disabled
            return torch.zeros_like(x)

        x_top = x[:, :, :split_h, :]
        orig_dtype = x.dtype

        # pytorch_wavelets does not support fp16, so run the DWT in fp32.
        with torch.autocast(device_type=x.device.type, enabled=False):
            self.dwt.float()
            _, yh = self.dwt(x_top.float())
            # yh[0]: (B, C, 3, H', W') -> (B, 3C, H', W'); see set_channel_order().
            yh_tensor = yh[0]
            if _channel_order == "legacy":
                yh_tensor = yh_tensor.permute(0, 2, 1, 3, 4)
            yh_tensor = yh_tensor.reshape(B, -1, yh_tensor.shape[-2], yh_tensor.shape[-1])

        top = self.upsample(self.edge_conv(yh_tensor.to(orig_dtype)))
        if top.shape[-2:] != (split_h, W):
            top = F.interpolate(top, size=(split_h, W), mode="nearest")

        if _use_ramp:
            ramp = torch.linspace(1.0, 0.0, steps=split_h, device=x.device, dtype=top.dtype)
            top = top * ramp.view(1, 1, split_h, 1)

        bottom = torch.zeros(B, C, H - split_h, W, device=x.device, dtype=top.dtype)
        return torch.cat([top, bottom], dim=2)


    def _forward_masked(self, x, mask):
        B, C, H, W = x.shape
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            self.dwt.float()
            _, yh = self.dwt(x.float())
            yh_tensor = yh[0]
            if _channel_order == "legacy":
                yh_tensor = yh_tensor.permute(0, 2, 1, 3, 4)
            yh_tensor = yh_tensor.reshape(B, -1, yh_tensor.shape[-2], yh_tensor.shape[-1])
        out = self.upsample(self.edge_conv(yh_tensor.to(orig_dtype)))
        if out.shape[-2:] != (H, W):
            out = F.interpolate(out, size=(H, W), mode="nearest")
        m = F.interpolate(mask.to(device=x.device, dtype=out.dtype), size=(H, W), mode="area")
        if m.shape[0] not in (1, B):
            raise ValueError(f"region mask batch {m.shape[0]} for a batch of {B}")
        return out * m


class WaveletFusionBlock(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            return torch.cat(x, dim=1)
        return x


_CUSTOM = {"WTCBlock": WTCBlock, "WaveletFusionBlock": WaveletFusionBlock}


def register() -> None:
    """Make the custom layers visible to Ultralytics and to ``torch.load``.

    * ``ultralytics.nn.tasks`` resolves YAML layer names from its own globals.
    * The original checkpoints were saved from training scripts run as
      ``__main__``, so the pickled class path is ``__main__.WTCBlock``.
      Exposing the classes on ``__main__`` lets those checkpoints load.
    """
    import ultralytics.nn.tasks as tasks

    main = sys.modules["__main__"]
    for name, cls in _CUSTOM.items():
        setattr(tasks, name, cls)
        setattr(main, name, cls)
