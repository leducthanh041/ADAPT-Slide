"""IND10 Task-IL with frozen task heads and optional student-only TTA."""

import argparse
import sys

from adapt_slide.tta_losses import diversity_loss, entropy_loss
from eval_adapt_slide import StudentAdaptation
from eval_mergeslide import main


class TaskStudentAdaptation(StudentAdaptation):
    """Task-IL student with local class entropy and diversity."""

    def classification_loss(self, logits):
        return entropy_loss(logits) - diversity_loss(logits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--method", choices=("mergeslide", "adapt_slide"), required=True)
    args, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    main(TaskStudentAdaptation if args.method == "adapt_slide" else None, task_il=True)
