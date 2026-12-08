"""Plan a dataset with an existing fingerprint."""
from nnunet_coverage_cap.planners import nnUNetPlannerCoverageCap


if __name__ == "__main__":
    planner = nnUNetPlannerCoverageCap("DatasetXXX")
    plans = planner.plan_experiment()
    print(plans["configurations"]["3d_fullres"]["patch_size"])
