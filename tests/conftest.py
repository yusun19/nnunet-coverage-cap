import json

import nibabel as nib
import numpy as np
import pytest
import torch

from nnunetv2.experiment_planning.experiment_planners import default_experiment_planner


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.delenv("NNUNET_COVCAP_GUARD", raising=False)
    name = "Dataset001_Synthetic"
    raw = tmp_path / "raw" / name
    pre = tmp_path / "pre" / name
    raw.mkdir(parents=True)
    pre.mkdir(parents=True)
    mask = np.zeros((48, 40, 16), dtype=np.uint8)
    mask[2:8, 3:13, 4:7] = 1
    nib.save(nib.Nifti1Image(mask, np.eye(4)), raw / "mask.nii.gz")
    metadata = {
        "channel_names": {"0": "MRI"}, "labels": {"background": 0, "target": 1},
        "numTraining": 1, "file_ending": ".nii.gz", "overwrite_image_reader_writer": "NibabelIO",
        "dataset": {"sample": {"images": ["unused.nii.gz"], "label": "mask.nii.gz"}},
    }
    fingerprint = {
        "shapes_after_crop": [[16, 40, 48]], "spacings": [[1, 1, 1]],
        "median_relative_size_after_cropping": 1, "foreground_intensity_properties_per_channel": {},
    }
    (raw / "dataset.json").write_text(json.dumps(metadata))
    (pre / "dataset_fingerprint.json").write_text(json.dumps(fingerprint))
    monkeypatch.setattr(default_experiment_planner, "nnUNet_raw", str(raw.parent))
    monkeypatch.setattr(default_experiment_planner, "nnUNet_preprocessed", str(pre.parent))
    with torch.device("meta"):
        yield name
