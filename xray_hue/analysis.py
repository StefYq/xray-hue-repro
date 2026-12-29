"""Matched training-seed comparisons for the paper. Scores are percentages."""
from itertools import combinations, product
from statistics import mean, stdev

from .followup import SEEDS, WIDTHS, METRICS, read, scores, check, choose, write

MODELS = ("Base", "C3", "A20", "C4", "A60")
RADII = dict(zip(MODELS[1:], WIDTHS))
VIEWS = ("clean", "minus50", "plus50")
ABLATIONS = ("C3NoGain", "C3NoNoise", "C3", "C4NoGain", "C4NoNoise", "C4")
TARGETS = {"domain2": 3657, "domain3": 5027}


def summary(row, field, values):
    row[field + "_mean"] = mean(values)
    row[field + "_sd"] = stdev(values)


def difference(left, right):
    return [x - y for x, y in zip(left, right, strict=True)]


def load_grid(rows, expected):
    """Reject incomplete grids and changes of checkpoint between views."""
    grid, weights = {}, {}
    for row in rows:
        model, seed = row.get("model", row.get("arm")), int(row["seed"])
        key = model, seed, row.get("split", "test"), row["view"]
        check(key not in grid and expected.get(key) == int(row["images"]), f"Invalid cell {key}")
        digest = row["weight_sha256"]
        check(len(digest) == 64 and weights.setdefault((model, seed), digest) == digest,
              f"Checkpoint mismatch {key}")
        grid[key] = scores(row)
    check(grid.keys() == expected.keys(), f"Missing cells {expected.keys() - grid.keys()}")
    return grid, weights


def ablations(data, out):
    views = VIEWS + ("gain", "noise")
    expected = {k: 1776 for k in product(ABLATIONS, SEEDS, ("test",), views)}
    grid, _ = load_grid(read(data / "opixray_ablation.csv"), expected)
    rows, effects = [], []
    for metric, view in product(METRICS, views + ("minimum",)):
        values = {}
        for arm in ABLATIONS:
            def score(seed, v):
                return grid[arm, seed, "test", v][metric]
            values[arm] = [min(score(s, "minus50"), score(s, "plus50"))
                           if view == "minimum" else score(s, view) for s in SEEDS]
            row = dict(arm=arm, gain=not arm.endswith("NoGain"), noise=not arm.endswith("NoNoise"),
                       hue_deg=40 if arm.startswith("C4") else 0, view=view, metric=metric)
            summary(row, "score_pct", values[arm])
            rows.append(row)
        for arm, ref in (("C4", "C3"), ("C4NoGain", "C3NoGain"), ("C4NoNoise", "C3NoNoise"),
                         ("C4", "C4NoGain"), ("C4", "C4NoNoise"),
                         ("C3", "C3NoGain"), ("C3", "C3NoNoise")):
            row = dict(arm=arm, reference=ref, view=view, metric=metric)
            delta = difference(values[arm], values[ref])
            summary(row, "difference_pp", delta)
            row.update({f"seed_{s}_pp": v for s, v in zip(SEEDS, delta)})
            effects.append(row)
    write(out / "opixray_ablation.csv", rows)
    write(out / "opixray_ablation_effects.csv", effects)


def domain1(grid, sample, rule):
    """Select from validation only. The test split is summarized separately."""
    rows, contrasts, sweep = [], [], []
    for split, metric in product(("val", "test"), METRICS):
        values = {}
        for arm in MODELS:
            v = {view: [grid[arm, seed, split, view][metric] for seed in SEEDS] for view in VIEWS}
            v["minimum"] = list(map(min, v["minus50"], v["plus50"]))
            v["loss"] = difference(v["clean"], v["minimum"])
            values[arm] = v
            row = dict(sample=sample, split=split, metric=metric, arm=arm, R=RADII.get(arm, ""))
            for name, seq in v.items():
                summary(row, name + ("_pp" if name == "loss" else "_pct"), seq)
            rows.append(row)
        for ref, arm in combinations(MODELS, 2):
            row = dict(sample=sample, split=split, metric=metric, arm=arm, reference=ref)
            for name, seq in values[arm].items():
                summary(row, name + "_pp", difference(seq, values[ref][name]))
            contrasts.append(row)
        if split != "val" or metric != "mAP50":
            continue
        for group, indices in [("pooled", range(len(SEEDS))), *[(str(s), [i]) for i, s in enumerate(SEEDS)]]:
            candidates = []
            for arm, radius in RADII.items():
                drop = difference(values["C3"]["clean"], values[arm]["clean"])
                candidates.append(dict(R=radius, drop_pp=mean(drop[i] for i in indices),
                                       W_pct=mean(values[arm]["minimum"][i] for i in indices)))
            for eps, tau in product(rule["epsilon_sweep_pp"], rule["tau_sweep_pp"]):
                sweep.append(dict(sample=sample, group=group, epsilon_pp=eps, tau_pp=tau,
                                  selected_R=choose(candidates, eps, tau)))
    return rows, contrasts, sweep


def targets(grid, data, out):
    raw, means, contrasts = [], [], []
    for domain, metric in product(TARGETS, METRICS):
        changes = {}
        for arm in MODELS:
            orig = [grid[arm, s, domain, "original"][metric] for s in SEEDS]
            rec = [grid[arm, s, domain + "_pds", "recolored"][metric] for s in SEEDS]
            g = changes[arm] = difference(rec, orig)
            row = dict(domain=domain, arm=arm, metric=metric, images=TARGETS[domain])
            for name, seq in (("original_pct", orig), ("recolored_pct", rec), ("G_pp", g)):
                summary(row, name, seq)
            means.append(row)
            for i, seed in enumerate(SEEDS):
                raw.append(dict(domain=domain, arm=arm, metric=metric, seed=seed,
                                original_pct=orig[i], recolored_pct=rec[i], G_pp=g[i]))
        for ref, arm in combinations(MODELS, 2):
            row = dict(domain=domain, arm=arm, reference=ref, metric=metric)
            delta = difference(changes[arm], changes[ref])
            summary(row, "B_pp", delta)
            row.update({f"seed_{s}_pp": x for s, x in zip(SEEDS, delta)})
            contrasts.append(row)
    write(out / "pds_target_seeds.csv", raw)
    write(out / "pds_targets.csv", means)
    write(out / "pds_target_contrasts.csv", contrasts)
    originals = read(data / "domain2_originals.csv")
    by_id = {arm.lower() + "pds": arm for arm in MODELS}
    check(len(originals) == 10 and {(r["arm"], r["metric"]) for r in originals} == set(product(by_id, METRICS)),
          "Incomplete Domain 2 original scores")
    for r in originals:
        matched = grid[by_id[r["arm"]], 100, "domain2", "original"][r["metric"]]
        check(abs(matched - float(r["matched3657_pct"])) < 1e-6, "Unmatched Domain 2 scores")
        r["matched_minus_full_pp"] = matched - float(r["full4338_pct"])
    write(out / "pds_domain2_originals.csv", originals)


def analyze(data, out, rule):
    ablations(data, out)
    totals = [[], [], []]
    for sample, counts in (("full", {"val": 489, "test": 722}), ("excluded", {"val": 483, "test": 720})):
        expected = {k: counts[k[2]] for k in product(MODELS, SEEDS, counts, VIEWS)}
        if sample == "full":
            for arm, seed, domain in product(MODELS, SEEDS, TARGETS):
                expected[arm, seed, domain, "original"] = TARGETS[domain]
                expected[arm, seed, domain + "_pds", "recolored"] = TARGETS[domain]
        grid, weights = load_grid(read(data / f"pdsxray_{'units' if sample == 'full' else sample}.csv"), expected)
        if sample == "full":
            frozen = weights
            targets(grid, data, out)
        else:
            check(frozen == weights, "Exclusion analysis requires identical checkpoints")
        for total, part in zip(totals, domain1(grid, sample, rule)):
            total.extend(part)
    for name, rows in zip(("domain1", "domain1_contrasts", "selection_sensitivity"), totals):
        write(out / f"pds_{name}.csv", rows)
    return totals
