"""Foreground bounding-box extent in physical units."""
import numpy as np
from scipy.ndimage import find_objects


def training_extent_mm(dataset, reader, ignore_label, transpose_forward):
    """Return the largest class-specific 95th percentile along each plan axis."""
    lengths = {}
    for case in dataset.values():
        seg, props = reader.read_seg(case['label'])
        for label, box in enumerate(find_objects(seg[0].astype(np.int32)), start=1):
            if box is None or label == ignore_label:
                continue
            voxels = np.array([s.stop - s.start for s in box])
            lengths.setdefault(label, []).append(voxels * props['spacing'])
    if not lengths:
        raise ValueError("The extent guard requires foreground in the training labels")
    per_class = [np.percentile(values, 95, axis=0) for values in lengths.values()]
    return np.max(per_class, axis=0)[list(transpose_forward)]
