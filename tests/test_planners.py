import numpy as np
import pytest

from nnunet_coverage_cap.planners import (
    nnUNetPlannerCoverageCap, nnUNetPlannerResEncMCoverageCap,
    nnUNetPlannerResEncLCoverageCap, nnUNetPlannerResEncXLCoverageCap,
)
from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import ExperimentPlanner
from nnunetv2.experiment_planning.experiment_planners.residual_unets.residual_encoder_unet_planners import (
    nnUNetPlannerResEncM, nnUNetPlannerResEncL, nnUNetPlannerResEncXL,
)


@pytest.mark.parametrize("planner,parent", [
    (nnUNetPlannerCoverageCap, ExperimentPlanner),
    (nnUNetPlannerResEncMCoverageCap, nnUNetPlannerResEncM),
    (nnUNetPlannerResEncLCoverageCap, nnUNetPlannerResEncL),
    (nnUNetPlannerResEncXLCoverageCap, nnUNetPlannerResEncXL),
])
@pytest.mark.parametrize("cap", [1.0, 0.4])
def test_parent_identity(synthetic, planner, parent, cap):
    base = parent(synthetic)
    limited = planner(synthetic, coverage_cap=cap)
    if cap < 1:
        for obj in (base, limited):
            obj.dataset_fingerprint["shapes_after_crop"] = [[512, 512, 512]]
            obj.UNet_vram_target_GB = 0.5
    plans = base.plan_experiment()
    actual = limited.plan_experiment()
    assert actual["plans_name"] == plans["plans_name"] + ("_CovCap100" if cap == 1 else "_CovCap40")
    actual["plans_name"] = plans["plans_name"]
    assert actual["experiment_planner_used"] == planner.__name__
    actual["experiment_planner_used"] = parent.__name__
    for key, config in actual["configurations"].items():
        if "data_identifier" in config:
            assert config["data_identifier"] == limited.generate_data_identifier(key)
            config["data_identifier"] = base.generate_data_identifier(key)
    assert actual == plans


def test_unshrinkable_axis(synthetic):
    planner = nnUNetPlannerCoverageCap(synthetic)
    topology = planner.reduced_topology([1, 16], [1, 1], np.array([1, 32]), [1, 4])
    assert topology[3][0] == 1 and topology[3][1] < 16
    assert planner.reduced_topology([1, 16], [1, 1], np.array([1, 32]), [1, 4], [1, 16]) is None


def test_defaults_and_guard(synthetic):
    planner = nnUNetPlannerCoverageCap(synthetic)
    assert (planner.coverage_cap, planner.coverage_floor) == (0.4, 0.25)
    assert planner.min_extent_guard and planner.keep_parent_batch
    np.testing.assert_array_equal(planner.minimum_extent(np.ones(3)), [3, 10, 6])
    plan = planner.plan_experiment()["configurations"]["3d_fullres"]
    audit = planner.coverage_audit[plan["data_identifier"]]
    assert audit["cap_steps"] > 0
    assert plan["batch_size"] == audit["parent_batch"]


def test_missing_label(synthetic):
    planner = nnUNetPlannerCoverageCap(synthetic)
    planner.dataset["sample"]["label"] += ".missing"
    with pytest.raises((OSError, RuntimeError)):
        planner.minimum_extent(np.ones(3))
    planner.min_extent_guard = False
    assert planner.minimum_extent(np.ones(3)) is None


def test_floor_and_recalculated_batch(synthetic):
    planner = nnUNetPlannerCoverageCap(synthetic, coverage_cap=0.99, coverage_floor=0.99,
                                       keep_parent_batch=False, plans_suffix="_Floor")
    plan = planner.plan_experiment()["configurations"]["3d_fullres"]
    audit = planner.coverage_audit[plan["data_identifier"]]
    assert planner.plans_identifier.endswith("_Floor")
    assert audit["floor_stop"] and audit["cap_steps"] == 0
    assert tuple(plan["patch_size"]) == tuple(audit["memory_patch"])
    assert plan["batch_size"] == audit["final_batch"]


def test_invalid_bounds(synthetic):
    with pytest.raises(ValueError):
        nnUNetPlannerCoverageCap(synthetic, coverage_cap=0.2)
