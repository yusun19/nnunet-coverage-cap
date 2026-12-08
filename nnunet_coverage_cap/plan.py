"""Plan from an existing nnU-Net dataset fingerprint."""
import argparse

from .planners import (
    nnUNetPlannerCoverageCap, nnUNetPlannerResEncMCoverageCap,
    nnUNetPlannerResEncLCoverageCap, nnUNetPlannerResEncXLCoverageCap,
)


def main():
    families = {cls.__name__: cls for cls in (
        nnUNetPlannerCoverageCap, nnUNetPlannerResEncMCoverageCap,
        nnUNetPlannerResEncLCoverageCap, nnUNetPlannerResEncXLCoverageCap)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', help='Full dataset name or integer ID')
    parser.add_argument('-pl', choices=families, default=nnUNetPlannerCoverageCap.__name__)
    parser.add_argument('--coverage-cap', type=float)
    parser.add_argument('--coverage-floor', type=float)
    parser.add_argument('--min-extent-guard', action=argparse.BooleanOptionalAction)
    parser.add_argument('--keep-parent-batch', action=argparse.BooleanOptionalAction)
    parser.add_argument('--plans-suffix')
    options = vars(parser.parse_args())
    dataset = options.pop('dataset')
    planner = families[options.pop('pl')]
    planner(int(dataset) if dataset.isdecimal() else dataset, **options).plan_experiment()


if __name__ == "__main__":
    main()
