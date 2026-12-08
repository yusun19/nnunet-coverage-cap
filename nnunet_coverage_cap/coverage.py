"""Per-case patch coverage on the cropped fingerprint grids."""

import numpy as np
from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape


def case_shapes(fingerprint, transpose_forward, spacing):
    """Return resampled case shapes in configuration axis order."""
    axes = list(transpose_forward)[-len(spacing):]
    return np.asarray([
        compute_new_shape(np.asarray(shape)[axes], np.asarray(native_spacing)[axes], spacing)
        for shape, native_spacing in zip(fingerprint['shapes_after_crop'], fingerprint['spacings'], strict=True)
    ])


def coverage(shapes, patch):
    return np.prod(np.minimum(shapes, patch), axis=1, dtype=float) / np.prod(shapes, axis=1, dtype=float)
