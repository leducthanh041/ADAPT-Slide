import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def class_il_scores(targets, probabilities):
    """Compute ACC and macro recall over classes present in the evaluation set."""
    predictions = probabilities.argmax(axis=1)
    return {
        "acc": float((targets == predictions).mean()),
        "bacc": float(recall_score(targets, predictions, labels=np.unique(targets),
                                   average="macro", zero_division=0)),
    }


def class_il_fold_metrics(targets, probabilities, class_labels):
    """Compute pooled scores and per-class rows in global classifier order."""
    classes = np.arange(len(class_labels))
    predictions = probabilities.argmax(axis=1)
    recalls = recall_score(targets, predictions, labels=classes, average=None, zero_division=0)
    precisions = precision_score(targets, predictions, labels=classes, average=None, zero_division=0)
    rows = []
    for index, label in enumerate(class_labels):
        positive = targets == index
        support = int(positive.sum())
        auc = roc_auc_score(positive, probabilities[:, index]) if 0 < support < len(targets) else None
        rows.append((label, support, precisions[index], recalls[index], auc))

    pooled = class_il_scores(targets, probabilities)
    return {
        "pooled_acc": pooled["acc"],
        "pooled_bacc": pooled["bacc"],
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
    }, rows


def forgetting(results: list[list[float]]) -> float:
    """
    Compute average forgetting after the final task.

    results is a triangular list of lists:
        results[0] = [bacc_t0, bacc_t1]
        results[1] = [bacc_t0, bacc_t1, bacc_t2]
        ...
        results[T-2] = [bacc_t0, ..., bacc_tT-1]
    """
    n_rows  = len(results)
    max_len = max(len(r) for r in results)

    # Pad rows before converting to a dense array.
    for i in range(n_rows):
        results[i] += [0.0] * (max_len - len(results[i]))

    np_res        = np.array(results)
    best_per_task = np.max(np_res, axis=0)

    fgt = [best_per_task[i] - results[-1][i] for i in range(n_rows)]
    return float(np.mean(fgt))


def backward_transfer(results: list[list[float]]) -> float:
    """
    Compute average Backward Transfer (BWT).

    results[i][i] is the score for task i when task i is first evaluated in the
    triangular matrix; results[-1][i] is the score after all tasks.
    """
    n_rows = len(results)   # = NUM_TASKS - 1
    bwt = [results[-1][i] - results[i][i] for i in range(n_rows)]
    return float(np.mean(bwt))


def continual_class_il_scores(acc, counts):
    """Match the legacy prefix protocol: WSI-weighted ACC within each stage."""
    rows = [row[:i + 1].tolist() for i, row in enumerate(acc)]
    return {
        "macc_acc": float(np.mean([
            np.average(row, weights=counts[i, :i + 1]) for i, row in enumerate(rows)
        ])),
        "fgt_acc": forgetting([row.copy() for row in rows]),
        "bwt_acc": backward_transfer(rows),
    }


def pad_numpy_arrays(arrays: list[np.ndarray],
                     pad_value: float = 0.0) -> np.ndarray:
    """
    Pad arrays with different shapes to a common shape before stacking.
    """
    max_dim   = max(a.ndim for a in arrays)
    arrays    = [a.reshape((1,) * (max_dim - a.ndim) + a.shape) for a in arrays]
    max_shape = np.max([a.shape for a in arrays], axis=0)
    padded    = []
    for a in arrays:
        pw = [(0, max_shape[i] - a.shape[i]) for i in range(max_dim)]
        padded.append(np.pad(a, pw, constant_values=pad_value))
    return np.stack(padded)
