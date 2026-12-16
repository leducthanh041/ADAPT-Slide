"""Generate repeated 80/10/10 splits and audit their grouping constraints."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from itertools import combinations, zip_longest
from pathlib import Path


PARTS = ("train", "val", "test")
SEED = 42


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, header, rows):
    with path.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def index(rows):
    data = {r["slide_id"]: r for r in rows}
    assert len(data) == len(rows)
    return data


def groups(data, field):
    grouped = defaultdict(set)
    for sid, row in data.items():
        grouped[row[field]].add(sid)
    return grouped


def labels(data, ids):
    return Counter(data[s]["label"] for s in ids)


def load_splits(path):
    for fold in range(10):
        rows = read(path / f"splits_{fold}.csv")
        yield tuple({r[k] for r in rows if r[k]} for k in PARTS)


def export(path, data, splits, unit, design):
    path.mkdir(parents=True, exist_ok=False)
    classes = sorted(labels(data, data))
    mapping = {label: i for i, label in enumerate(classes)}
    write(path / f"{path.name}.csv", ("slide_id", "case_id", "label"),
          ((s, r["case_id"], r["label"]) for s, r in sorted(data.items())))
    audit = []
    signatures = set()
    for fold, split in enumerate(splits):
        assert set.union(*split) == data.keys()
        signature = tuple(map(frozenset, split))
        assert signature not in signatures
        signatures.add(signature)
        members = [{data[s][unit] for s in ids} for ids in split]
        assert all(not a & b for a, b in combinations(members, 2))
        for name, ids, member in zip(PARTS, split, members):
            counts = labels(data, ids)
            assert set(counts) == set(classes)
            audit.append((fold, name, len(ids), len(member), len({data[s]["case_id"] for s in ids}),
                          round(100 * len(ids) / len(data), 3),
                          ",".join(sorted(member)) if unit == "Laboratory" else "",
                          *(counts[c] for c in classes)))
        pairs = [[(s, mapping[data[s]["label"]]) for s in sorted(ids)] for ids in split]
        write(path / f"splits_{fold}.csv",
              ("", *(field for name in PARTS for field in (name, f"{name}_label"))),
              ((i, *(cell for pair in line for cell in pair))
               for i, line in enumerate(zip_longest(*pairs, fillvalue=("", "")))))
    assert len(signatures) == 10
    write(path / "split_audit.csv",
          ("fold", "split", "n_slides", "n_groups", "n_case_ids", "pct_slides", "laboratories",
           *classes), audit)
    (path / "protocol.json").write_text(json.dumps({
        "design": design, "group_key": unit, "n_splits": 10,
        "target_ratio": [0.8, 0.1, 0.1], "label_map": mapping,
        "seed_for_generated_splits": SEED,
    }, indent=2) + "\n")


def hero_ind(data, rng):
    by_label = groups(data, "label")
    for _ in range(10):
        train, val, test = set(), set(), set()
        for ids in by_label.values():
            shuffled = sorted(ids)
            rng.shuffle(shuffled)
            n = round(len(ids) / 10)
            val.update(shuffled[:n])
            test.update(shuffled[n:2*n])
            train.update(shuffled[2*n:])
        yield train, val, test


def hero_ood(data, rng):
    labs = groups(data, "Laboratory")
    entries = sorted(labs.items())
    target = len(data) / 10
    prevalence = labels(data, data)["Positive"] / len(data)
    candidates = []

    # Enumerate only subsets small enough for an approximately 10% holdout.
    def visit(start, chosen, ids):
        if len(ids) >= target - 3 and len(labels(data, ids)) == 2:
            rate = labels(data, ids)["Positive"] / len(ids)
            candidates.append((frozenset(chosen), ids, abs(rate - prevalence)))
        for i in range(start, len(entries)):
            lab, slides = entries[i]
            if len(ids) + len(slides) <= target + 3:
                visit(i + 1, (*chosen, lab), ids | slides)

    visit(0, (), set())
    # Prefer close sizes/class proportions, then sample distinct lab assignments.
    options = {}
    for _ in range(60000):
        val, test = rng.sample(candidates, 2)
        key = frozenset((val[0], test[0]))
        if val[0] & test[0] or key in options:
            continue
        score = sum(abs(len(x[1]) - target) + 20 * x[2] for x in (val, test))
        options[key] = (score, val, test)
    assert len(options) >= 10, "Not enough disjoint laboratory holdouts"
    for _, val, test in sorted(options.values(), key=lambda x: x[0])[:10]:
        yield set(data) - val[1] - test[1], val[1], test[1]


def bracs_holdout(data, rng):
    cases = groups(data, "case_id")
    official_test = sorted(c for c, ids in cases.items() if all(s.startswith("test_") for s in ids))
    totals = labels(data, data)

    def choose(pool):
        options = []
        for _ in range(500):
            patients = tuple(sorted(rng.sample(pool, 19)))
            ids = set.union(*(cases[c] for c in patients))
            counts = labels(data, ids)
            if counts.keys() == totals.keys():
                score = sum(abs(counts[k] - totals[k] / 10) for k in totals)
                options.append((score, patients, ids))
        return min(options, key=lambda option: option[:2])[1:]

    held_cases, test = choose(official_test)
    pool = sorted(set(cases) - set(held_cases))
    seen = set()
    while len(seen) < 10:
        patients, val = choose(pool)
        if patients not in seen:
            seen.add(patients)
            yield set(data) - val - test, val, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    hero = index(read(args.dataset / "wsi_dataset_annotation/herohe/herohe.csv"))
    metadata = {Path(r["new_filename"]).stem: r for r in read(args.dataset / "HEROHE/merged_groundtruth.csv")}
    bracs = index(read(args.dataset / "BRACS/brcas.csv"))
    assert len(hero) == 508 and len(bracs) == 546
    for sid, row in hero.items():
        assert metadata[sid]["Final Result (Ground truth)"] == row["label"]
        assert (args.benchmark / f"HEROHE/h5_files/{sid}.h5").is_file()
        row["Laboratory"] = metadata[sid]["Laboratory"].strip()
        assert row["Laboratory"]
    for sid in bracs:
        assert (args.benchmark / f"BRCAS/10x_256px_0px_overlap/features_conch_v15/h5_files/{sid}.h5").is_file()
    for path, data, splits, unit, design in (
        ("ind/herohe", hero, hero_ind(hero, random.Random(SEED)), "slide_id", "Stratified WSI-level internal splits; patient identity not verified."),
        ("ood/herohe", hero, hero_ood(hero, random.Random(SEED)), "Laboratory", "Laboratory-disjoint repeated splits; approximate WSI ratio; patient identity not verified."),
        ("ind/bracs", bracs, load_splits(args.benchmark / "split/task_bracs"), "case_id", "Existing benchmark patient-disjoint internal splits; 151/19/19 patients."),
        ("ood/bracs", bracs, bracs_holdout(bracs, random.Random(SEED)), "case_id", "Fixed 19-patient test subset of the original test partition; 151/19/19 patients with varying validation. Patient holdout only, no verified source shift."),
    ):
        export(args.output / path, data, splits, unit, design)


if __name__ == "__main__":
    main()
