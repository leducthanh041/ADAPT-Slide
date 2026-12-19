# TITAN merging baselines

From the repository root, run `GPU=5 bash scripts/merging_baselines/run_baselines.sh all`.
Use one of GPU 5, 6 or 7. The runner never launches concurrent jobs. The default
order is IND forward, IND reverse, OOD forward, with NUFILT then DOP in each.
Each method runs check, merge, classil, continual, taskil, summary. Pass one of
these phases instead of all to run just that phase.

- METHOD=nufilt or dop selects one method.
- SETTING=ind ORDER=forward or reverse selects one IND order. SETTING=ood uses forward.
- FOLD_START=0 FOLD_END=10 selects folds 0 through 9 (exclusive end).
- MAX_SLIDES=1 is a smoke test, **not** a paper run: two optimization iterations,
  one test slide per task, separate smoke_1 directory including temporary checkpoints.
- PYTHON_BIN and BENCHMARK_ROOT override the local Python and dataset paths.
  TITAN is loaded from the local Hugging Face cache by default.

## Resume

Repeat the same command. Per-method locks prevent concurrent writers. Each merge
stage becomes reusable after its .pth and .json checksum have been committed.
An interrupted stage is rerun; there is no intra-optimizer resume. A checksum
mismatch or changed source metadata stops the run for inspection. Do not mix
revisions of TITAN, features or splits in the same directory. The runner checks
source paths, sizes and mtimes, not the contents of the feature and split datasets.

Final Class-IL and Task-IL resume at fold boundaries. Continual Class-IL also
caches completed stages within an interrupted fold. Results live under
logs/{10,8}_tasks/{setting}_{order}/merging_baselines/{method}/. Each phase has
stdout.log; the summary phase aggregates all completed folds into results.csv.
The summary includes the number of completed folds: require 10 for publication.
Accuracy and F1 are fractions in JSON and percentages in results.csv. FGT and
BWT are reported in percentage points in CSV. Standard deviation uses ddof=0.

## Protocol

These are backbone-only ports, not exact reproductions of the CLIP experiments.
Both start with task_0.pt, never shuffle the stream, and do not adapt at test time.
Class-IL uses TITAN prompt classification; Task-IL uses the frozen expert head.
The slide backbone uses FP32 on Turing, BF16 autocast on Ampere or newer.
For precise comparisons use the same hardware and inference precision.

- DOP (EnnengYang/DOP, 6ddf5c8): all nn.Linear weights even on a frozen TITAN,
  Adam, loss-normalized two-objective MGDA and EMA; average other floating
  tensors. Include the SVD threshold-crossing value, guard division by zero,
  keep identical weights and use the nonzero expert if one task vector is zero.
- NUFILT (zihuanqiu/NUFILT, 4cd298f): initialize from the first complete expert
  per Algorithm 1, not from a projection of that expert against a zero vector.
  Apply equations 15-17 to linear weights matching attn or fc1. Nonselected
  tensors retain their previous value. Use independent Adam per layer since
  the objective is a sum over disjoint parameters. Skip zero incoming vectors.
  Per-stage seeds ensure restarting a stage does not depend on the previous RNG.
