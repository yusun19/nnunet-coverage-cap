# Patch coverage caps for nnU-Net

When memory permits, nnU-Net can plan a training patch close to the size of an entire image. These planners add a coverage limit after nnU-Net sizes the patch for its memory budget. For training case $i$, let $s_{id}$ be its cropped extent in voxels along axis $d$ after resampling to the configuration spacing, and let $p_d$ be the patch extent. The covered fraction is

$$
C_i(p) = \frac{\prod_d \min(p_d,s_{id})}{\prod_d s_{id}}.
$$

The planner uses the median of the per-case fractions. It takes cropped shapes and native spacings from the dataset fingerprint, applies nnU-Net's axis permutation and shape rounding, and uses the last two transposed axes for a 2D configuration.

## Installation

In the Python environment containing nnU-Net, install the package and register its planners.

```sh
pip install git+https://github.com/yusun19/nnunet-coverage-cap.git
coverage-cap-install
```

To install from a local copy instead, run `pip install ./nnunet-coverage-cap`.

The installer copies the planner module into the active installation's `nnunetv2/experiment_planning/experiment_planners/` directory. Run it again after updating the package. This makes the four class names available to the native `-pl` option.

## Quick start

Set `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` as usual. For a dataset with an existing fingerprint, replace `XXX` with the integer ID of `DatasetXXX` and run planning.

```sh
nnUNetv2_plan_experiment -d XXX -pl nnUNetPlannerCoverageCap
```

The same class can be selected in the combined workflow.

```sh
nnUNetv2_plan_and_preprocess -d XXX -pl nnUNetPlannerCoverageCap
```

From Python, pass the full dataset name or an integer ID.

```python
from nnunet_coverage_cap.planners import nnUNetPlannerResEncLCoverageCap

planner = nnUNetPlannerResEncLCoverageCap("DatasetXXX", coverage_cap=0.40)
plans = planner.plan_experiment()
print(plans["configurations"]["3d_fullres"]["patch_size"])
```

Choose `nnUNetPlannerCoverageCap` for the default network or `nnUNetPlannerResEncMCoverageCap`, `nnUNetPlannerResEncLCoverageCap`, or `nnUNetPlannerResEncXLCoverageCap` for a residual encoder.

## Parameters

| Python attribute or keyword | Planning CLI option | Default | Effect |
| --- | --- | --- | --- |
| `coverage_cap` | `--coverage-cap` | 0.40 | Begin cap-driven reduction above this median fraction. |
| `coverage_floor` | `--coverage-floor` | 0.25 | Stop before accepting a step below this median fraction. The default equals the threshold below which nnU-Net v2.6.2 adds a low-resolution configuration. |
| `min_extent_guard` | `--[no-]min-extent-guard` | True | Protect foreground extents during cap-driven steps; called the target-extent guard in the paper. |
| `keep_parent_batch` | `--[no-]keep-parent-batch` | True | Keep the memory-limited parent batch. Disabling this option recalculates batch on the final patch. |
| `plans_suffix` | `--plans-suffix` | derived | Append the cap percentage to the parent plans identifier, e.g. `nnUNetPlans_CovCap40`. A supplied suffix replaces the derived suffix. |

```sh
coverage-cap-plan DatasetXXX -pl nnUNetPlannerCoverageCap --no-min-extent-guard --plans-suffix _Unguarded
```

The upstream CLI accepts `-overwrite_plans_name` to change the base name. Set `NNUNET_COVCAP_GUARD=0` for unguarded planning through the upstream CLI. An explicit Python guard argument takes precedence.

Only 2D and 3D full-resolution configurations undergo cap-driven reduction. Single-plane configurations retain the memory-limited patch. Memory-driven reduction runs independently of the guard. If an axis cannot shrink, the planner tries the next axis in relative-size order. The floor, divisibility and guard can stop reduction above the cap. At a cap of 1.0, or for a configuration already within the cap, the parent configuration is preserved apart from identifiers associated with the plans name.

### Training labels

On the first cap-driven step with protection enabled, the planner uses the dataset's nnU-Net reader to read each training segmentation. Standard datasets use `$nnUNet_raw/DatasetXXX/labelsTr`; datasets with an explicit `dataset` mapping in `dataset.json` use each entry's `label` path. For each positive class except the ignore label, it measures the bounding box per axis in physical units. It takes the 95th percentile across cases containing that class and then the maximum across classes per axis. A cap-driven step must keep the reduced axis at least that long at the configuration spacing. The planner caches the extent for subsequent configurations.

Missing or unreadable labels raise a reader error when the guard is needed. A set of labels without foreground also raises an error. To plan explicitly without labels, disable the guard. nnU-Net still needs its usual dataset metadata and reader selection.

## Report

Supply the plans followed by the matching fingerprint. The output is CSV with one median fraction per configuration, including inherited configurations.

```sh
coverage-cap-report "$nnUNet_preprocessed/DatasetXXX/nnUNetPlans_CovCap40.json" \
    "$nnUNet_preprocessed/DatasetXXX/dataset_fingerprint.json"
```

## Compatibility and citation

Tested with nnU-Net v2.6.2. Other versions are untested.

Sun et al., “More Context Is Not Always Better: Capping Patch Coverage for Cross-Center nnU-Net Segmentation of MRI”, MIDL 2027 (under review).
