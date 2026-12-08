"""Print median patch coverage for every configuration of an existing plan."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from .coverage import case_shapes, coverage


def median_coverages(plans, fingerprint):
    manager = PlansManager(plans)
    for name in plans['configurations']:
        config = manager.get_configuration(name)
        shapes = case_shapes(fingerprint, plans['transpose_forward'], config.spacing)
        yield name, float(np.median(coverage(shapes, config.patch_size)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plans', type=Path)
    parser.add_argument('fingerprint', type=Path)
    args = parser.parse_args()
    plans = json.loads(args.plans.read_text())
    fingerprint = json.loads(args.fingerprint.read_text())
    writer = csv.writer(sys.stdout)
    writer.writerow(['configuration', 'median_coverage'])
    writer.writerows(median_coverages(plans, fingerprint))


if __name__ == "__main__":
    main()
