"""Extended Task-IL with frozen task heads and optional IND10 forward TTA."""

import argparse
import sys

from eval_adapt_slide import TaskILAdaptation
from eval_mergeslide import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--method", choices=("mergeslide", "adapt_slide"), required=True)
    args, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    main(TaskILAdaptation if args.method == "adapt_slide" else None, task_il=True)
