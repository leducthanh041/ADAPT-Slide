"""Build paired WSI-level CAMELYON17 splits using WILDS center assignments."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from itertools import combinations, zip_longest
from pathlib import Path


LABELS = {"negative": 0, "itc": 1, "micro": 2, "macro": 3}
SOURCE = (0, 3, 4)
SEED = 42


def write_csv(path, fields, rows):
    with path.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rotating-ood", action="store_true")
    parser.add_argument("--all-centers-ind", action="store_true",
                        help="Use all five centers for patient-disjoint IND splits.")
    args = parser.parse_args()
    if args.rotating_ood and args.all_centers_ind:
        parser.error("Choose either --rotating-ood or --all-centers-ind")
    with (args.dataset / "slide_level_labels_train.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: row["slide_id"])
    cases = defaultdict(list)
    features = args.dataset / "All/10x_256px_0px_overlap/pt_files"
    assert len({r["slide_id"] for r in rows}) == len(rows)
    for row in rows:
        case = row["case_id"]
        slide = row["slide_id"]
        assert slide.startswith(case + "_node_") and row["label"] in LABELS
        assert (features / f"{slide}.pt").is_file(), slide
        cases[case].append(row)
    assert set(cases) == {f"patient_{i:03d}" for i in range(100)}
    assert all(len(slides) == 5 for slides in cases.values())

    def center(case):
        return int(case.rsplit("_", 1)[1]) // 20

    by_center = {c: {p for p in cases if center(p) == c} for c in range(5)}
    source_centers = tuple(by_center) if args.all_centers_ind else SOURCE
    rng = random.Random(SEED)
    rounds = []
    for _ in range(2):
        groups = [set() for _ in range(5)]
        for c in source_centers:
            patients = sorted(by_center[c])
            rng.shuffle(patients)
            # Spread highest slide labels across groups, four patients per center.
            patients.sort(key=lambda p: max(LABELS[r["label"]] for r in cases[p]))
            for i, patient in enumerate(patients):
                groups[i % len(groups)].add(patient)
        rounds.append(groups)

    modes = ("rotating_ood",) if args.rotating_ood else ("ind", "ood")
    if args.all_centers_ind:
        modes = ("ind",)
    for mode in modes:
        out = args.output / mode / "camelyon17"
        out.mkdir(parents=True, exist_ok=False)
        columns = ("train", "val", "test")
        audit = []
        eligible = set.union(*rounds[0]) if mode == "ind" else set(cases)
        write_csv(out / "camelyon17.csv", ("slide_id", "case_id", "label"),
                  ((r["slide_id"], r["case_id"], r["label"]) for r in rows
                   if r["case_id"] in eligible))
        for fold in range(10):
            if args.rotating_ood:
                test_center, repeat = divmod(fold, 2)
                val_center = (test_center + repeat + 1) % 5
                val, test = by_center[val_center], by_center[test_center]
                train = set(cases) - val - test
                expected_sites = [set(by_center) - {val_center, test_center},
                                  {val_center}, {test_center}]
            else:
                repeat, group = divmod(fold, 5)
                groups = rounds[repeat]
                ind_val, ind_test = groups[(group + 1) % len(groups)], groups[group]
                train = set.union(*groups) - ind_val - ind_test
                val, test = (ind_val, ind_test) if mode == "ind" else (by_center[1], by_center[2])
                expected_sites = [set(source_centers)] * 3 if mode == "ind" else [set(SOURCE), {1}, {2}]
            split = (train, val, test)
            assert all(not a & b for a, b in combinations(split, 2))
            sites = [{center(case) for case in part} for part in split]
            assert sites == expected_sites
            slide_lists = []
            for name, patients, centers in zip(columns, split, sites):
                slides = [r for patient in sorted(patients) for r in cases[patient]]
                counts = Counter(r["label"] for r in slides)
                if not args.rotating_ood:
                    assert set(counts) == set(LABELS), (mode, fold, name, counts)
                slide_lists.append([r["slide_id"] for r in slides])
                audit.append((fold, name, len(patients), len(slides),
                              ",".join(map(str, sorted(centers))), *(counts[k] for k in LABELS)))
            write_csv(out / f"splits_{fold}.csv", ("", *columns),
                      ((i, *line) for i, line in enumerate(zip_longest(*slide_lists, fillvalue=""))))
        write_csv(out / "split_audit.csv",
                  ("fold", "split", "patients", "slides", "centers", *LABELS), audit)
        protocol = {
            "mode": mode, "input": "slide_level_labels_train.csv", "seed": SEED,
            "unit": "patient", "folds": 10, "center_rule": "patient_number // 20",
            "source_centers": source_centers, "ood_val_center": 1, "ood_test_center": 2,
            "label_map": LABELS,
            "fold_rule": "Two rounds of five source patient groups. For fold f, "
                         "IND test group f%5 and IND val group (f+1)%5 in round f//5.",
        }
        if mode == "ind":
            del protocol["ood_val_center"], protocol["ood_test_center"]
            protocol["paired_with_rotating_ood"] = False
        elif mode == "ood":
            protocol["fold_rule"] += " Fixed-center variant: replace val/test with centers 1/2."
        if args.rotating_ood:
            for key in ("seed", "source_centers", "ood_val_center", "ood_test_center"):
                del protocol[key]
            protocol.update(folds=10, fold_rule="test=fold//2; val=(test+1+fold%2)%5; train=remaining centers",
                            independent_test_centers=5)
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
