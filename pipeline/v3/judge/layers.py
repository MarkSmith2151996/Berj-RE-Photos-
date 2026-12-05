"""Composition helper for RGB/RGBA presets using registered numeric arrays."""
import numpy as np


def blend_layers(sectors, selected, baseline):
    """Apply selected patches with overlapping weights and retain the base elsewhere.

    Pass registered float layers (premultiplied if transparent), or integer RGB.
    """
    base = baseline.astype(np.float32)
    delta = np.zeros_like(base)
    weights = np.zeros(base.shape[:2],np.float32)
    for sector in sectors:
        r = sector.region
        w = sector.weight
        weights[r] += w
        delta[r] += w[...,None]*(selected[sector.id].astype(np.float32)-base[r])
    result = base + delta/np.maximum(1,weights)[...,None]
    if np.issubdtype(baseline.dtype,np.integer):
        limits = np.iinfo(baseline.dtype)
        result = np.clip(np.rint(result),limits.min,limits.max)
    return result.astype(baseline.dtype)
