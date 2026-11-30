"""Publish FP8 weight tiles that actually changed.

The result is bitwise identical to the newly quantized codes and scales.
Tiles whose codes and scales already match are not copied.
"""
from __future__ import annotations

import torch


def commit_changed_tiles(stored_codes, stored_scales, new_codes, new_scales, *, tile=128):
    if tile != 128:
        raise ValueError("FP8 weight tiles are 128")
    if (stored_codes.shape != new_codes.shape or stored_scales.shape != new_scales.shape
            or stored_codes.dtype != new_codes.dtype or stored_scales.dtype != new_scales.dtype):
        raise ValueError("stored and new FP8 tiles must have the same shape and dtype")
    if stored_codes.ndim != 2 or stored_codes.shape[0] % tile or stored_codes.shape[1] % tile:
        raise ValueError("FP8 weight codes must be a 128-aligned matrix")
    if not stored_codes.is_contiguous() or not new_codes.is_contiguous():
        raise ValueError("FP8 weight codes must be contiguous")
    rows, cols = stored_codes.shape[0] // tile, stored_codes.shape[1] // tile
    if stored_scales.shape != (rows, cols):
        raise ValueError("FP8 weight scales must be one value per 128x128 tile")
    stored_tiles = stored_codes.view(rows, tile, cols, tile)
    new_tiles = new_codes.view(rows, tile, cols, tile)
    changed = (stored_tiles != new_tiles).any(dim=1).any(dim=2)
    changed = torch.logical_or(changed, stored_scales != new_scales)
    if bool(changed.any()):
        mask = changed[:, None, :, None].expand_as(stored_tiles)
        stored_tiles[mask] = new_tiles[mask]
        stored_scales[changed] = new_scales[changed]
    return stored_codes, stored_scales, int(changed.sum())
