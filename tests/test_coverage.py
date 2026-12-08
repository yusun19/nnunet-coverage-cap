import numpy as np

from nnunet_coverage_cap.coverage import case_shapes, coverage
from nnunet_coverage_cap.report import median_coverages
from nnunet_coverage_cap.guard import training_extent_mm


def test_clipping_and_configuration_axes():
    fp = {"shapes_after_crop": [[6, 4, 10], [8, 4, 5]], "spacings": [[2, 1, 2]] * 2}
    shapes = case_shapes(fp, [2, 0, 1], [2, 1])
    np.testing.assert_array_equal(shapes, [[6, 4], [8, 4]])
    np.testing.assert_allclose(coverage(shapes, [4, 8]), [4 / 6, 1 / 2])
    plans = {"transpose_forward": [2, 0, 1], "configurations": {
        "2d": {"spacing": [2, 1], "patch_size": [4, 8], "architecture": {}},
        "inherited": {"inherits_from": "2d", "patch_size": [8, 8]},
    }}
    result = dict(median_coverages(plans, fp))
    assert np.isclose(result["2d"], (4 / 6 + 1 / 2) / 2)
    assert result["inherited"] == 1


def test_class_percentiles_and_ignore():
    masks = {}
    for index, extent in enumerate([2, 6]):
        mask = np.zeros((1, 12, 10, 8), dtype=np.int16)
        mask[0, :extent, 0, 0] = 1
        mask[0, 0, 1:5, 0] = 2
        mask[0, -1, -1, :] = 3
        masks[index] = mask

    class Reader:
        def read_seg(self, key):
            return masks[key], {"spacing": [2, 1, 3]}

    dataset = {i: {"label": i} for i in masks}
    np.testing.assert_allclose(training_extent_mm(dataset, Reader(), 3, [2, 0, 1]), [3, 11.6, 4])
