"""Canonical dimensions for the motion-aligned cross-spectrum descriptor.

Keep these values in one place because the projection input dimension depends on
the aligned sequence length and the number of segments.
"""
from __future__ import annotations

SPECTRAL_ALIGN_STEPS = 32
SPECTRAL_NUM_SEGMENTS = 4
SPECTRAL_SEGMENT_LENGTH = SPECTRAL_ALIGN_STEPS // SPECTRAL_NUM_SEGMENTS
SPECTRAL_RFFT_BINS = SPECTRAL_SEGMENT_LENGTH // 2 + 1
SPECTRAL_DESCRIPTOR_DIM = 2 * SPECTRAL_RFFT_BINS


def validate_spectral_dimensions() -> None:
    if SPECTRAL_ALIGN_STEPS % SPECTRAL_NUM_SEGMENTS != 0:
        raise ValueError("aligned steps must be divisible by the number of segments")
    if (SPECTRAL_SEGMENT_LENGTH, SPECTRAL_RFFT_BINS, SPECTRAL_DESCRIPTOR_DIM) != (8, 5, 10):
        raise ValueError("unexpected normalized cross-spectrum dimensions")


validate_spectral_dimensions()
