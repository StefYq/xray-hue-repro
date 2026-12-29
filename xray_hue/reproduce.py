
"""Recompute the manuscript's main tables from archived official results."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from hashlib import sha256
import math

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (100, 123, 2026)
ARMS = ("Base", "BaseHue40", "C3", "A20", "C4")


def read(name):
    with (ROOT/"results"/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(out, name, rows):
    with (out/name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def unique(rows, key):
    index = {}
    for row in rows:
        k = key(row)
        if k in index:
            raise ValueError(f"duplicate result: {k}")
        index[k] = row
    return index


def stats(row, key, values):
    row[key+"_mean"] = mean(values)
    row[key+"_sd"] = stdev(values)


def pct(row, metric="mAP50"):
    return 100*float(row[metric])


def quantile(values, q):
    values = sorted(values)
    index = (len(values)-1)*q
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (index-lo)*(values[hi]-values[lo])


def require_round(value, expected):
    if f"{value:.2f}" != expected:
        raise ValueError(f"published value check failed: {value:.9f} vs {expected}")



def reproduce_extension(out, validation):
    """Use the frozen validation table without reselecting on the test set."""
    from .followup import holdout
    meta = json.loads((ROOT/"results"/"holdout_provenance.json").read_text(encoding="utf-8"))
    for path, digest in meta["hashes"].items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Holdout file checksum mismatch: {path}")
    scores = holdout(read("pds_holdout_units.csv"), meta["weights"], validation)
    write(out, "pds_holdout_summary.csv", scores)
    draws = read("pdsxray_seed100_bootstrap_draws.csv") + read("a60pds_s100_draws.csv")
    by_id = unique(draws, lambda r: (int(r["domain"]), int(r["replicate"]), r["arm"]))
    baseline = unique(read("pdsxray_seed100_bootstrap_summary.csv"),
                      lambda r: (int(r["domain"]), r["arm"]))
    points = json.loads((ROOT/"results"/"a60pds_s100_points.json").read_text(encoding="utf-8"))
    if len(by_id) != 10000 or len(baseline) != 8:
        raise ValueError("Incomplete paired bootstrap archive")
    output = []
    if any(not math.isfinite(float(row[k])) for row in draws for k in ("G50", "G95")):
        raise ValueError("Non-finite paired bootstrap measurement")
    for domain, count in ((2, 3657), (3, 5027)):
        for j, (metric, key) in enumerate((("mAP50", "G50"), ("mAP50_95", "G95"))):
            a60 = [float(by_id[domain, i, "a60pds"][key]) for i in range(1000)]
            for arm in ("within_A60", "basepds", "c3pds", "a20pds", "c4pds"):
                estimate = points[str(domain)][j]
                values = a60
                if arm != "within_A60":
                    estimate -= float(baseline[domain, arm][key + "_pp"])
                    values = [v - float(by_id[domain, i, arm][key]) for i, v in enumerate(a60)]
                output.append(dict(domain=domain, images=count, training_seed=100,
                                   bootstrap_seed=20261125, draws=1000, metric=metric,
                                   arm="a60pds", reference=arm, estimate_pp=estimate,
                                   lower95_pp=quantile(values, 0.025),
                                   upper95_pp=quantile(values, 0.975)))
    write(out, "a60pds_s100_intervals.csv", output)


def main(out):
    out = Path(out).resolve()
    if any((ROOT / folder).resolve() in (out, *out.parents)
           for folder in ("results", "configs", "data", "xray_hue", ".git")):
        raise ValueError("Choose an output directory outside the source and input directories")
    out.mkdir(exist_ok=True, parents=True)
    config = json.loads((ROOT/"configs/experiments.json").read_text(encoding="utf-8"))
    rule = config["selection"]
    opix = unique(read("opixray_official.csv"),
                  lambda x: (x["detector"],x["arm"],int(x["seed"]),x["variant"]))
    angles = list(range(-50,51,10))
    additions = read("followup_official.csv")
    for r in additions:
        if r["arm"] == "a60pds":
            r["R"] = 60
            r["role"] = "selection" if r["view"] in ("clean", "minus50", "plus50") else "target"

    def opix_view(a):
        if not a:
            return "clean"
        return ("holdout_hue_" if abs(a)==40 else "color_hue_")+("minus" if a<0 else "plus")+str(abs(a))

    def ap(arm,s,a,metric="mAP50",detector="YOLO11n"):
        return pct(opix[detector,arm,s,opix_view(a)],metric)

    for r in additions:
        if r["arm"] == "basehue40":
            opix["YOLO11n", "BaseHue40", int(r["seed"]), opix_view(int(r["view"]))] = r
    o = []
    curves = []
    for arm in ARMS:
        summary = {"arm": arm}
        for metric in ("mAP50", "mAP50_95"):
            clean = [ap(arm, seed, 0, metric) for seed in SEEDS]
            worst = [min(ap(arm, seed, -50, metric), ap(arm, seed, 50, metric)) for seed in SEEDS]
            prefix = "" if metric == "mAP50" else metric + "_"
            stats(summary, prefix + "clean_pct", clean)
            stats(summary, prefix + "worst_side_pct", worst)
            stats(summary, prefix + "worst_side_loss_pp", [x-y for x,y in zip(clean,worst)])
        o.append(summary)
        for angle in angles:
            row = {"arm":arm,"angle_deg":angle}
            for metric in ("mAP50","mAP50_95"):
                scores = [ap(arm,s,angle,metric) for s in SEEDS]
                stats(row,metric+"_pct",scores)
                clean = [ap(arm, seed, 0, metric) for seed in SEEDS]
                prefix = "" if metric == "mAP50" else metric + "_"
                stats(row, prefix + "loss_vs_clean_pp", [x-y for x,y in zip(clean,scores)])
            curves.append(row)
    write(out,"opixray_worst_side.csv",o)
    write(out,"table_S3_opixray_11_angles.csv",curves)
    write(out,"opixray_single_seed_checks.csv",[
        dict(arm=a, seed=100, angle_deg=i, mAP50_pct=ap(a,100,i),
             mAP50_95_pct=ap(a,100,i,"mAP50_95"))
        for a in ("Base","C2","C3","A20","C4","HighMultiplicative") for i in (0,-20,20,-50,50)
    ])
    write(out,"opixray_cross_detector.csv", [
        dict(detector=d,arm=a,seed=100,angle_deg=i,mAP50_pct=ap(a,100,i,detector=d),
             mAP50_95_pct=ap(a,100,i,"mAP50_95",d),
             mAP50_95_loss_vs_clean_pp=ap(a,100,0,"mAP50_95",d)-ap(a,100,i,"mAP50_95",d),
             loss_vs_clean_pp=ap(a,100,0,detector=d)-ap(a,100,i,detector=d))
        for d in ("YOLO11n","YOLOv8n","RT-DETR-L") for a in ("Base","C3","C4") for i in angles
    ])

    pds_rows = read("pdsxray_official.csv")
    pds_rows.extend(r for r in additions if r["arm"] == "a60pds")
    pds = unique((row for row in pds_rows if row["arm"] != "basepds"),
                 lambda r:(int(r["R"]),int(r["seed"]),r["role"],r["view"]))
    candidates = rule["candidates_deg"]
    ref = rule["reference_R"]

    def sel(s,r,v):
        return pct(pds[r,s,"selection",v])

    def rank(seeds):
        ranked = []
        for r in candidates:
            clean = [sel(s,r,"clean") for s in seeds]
            drop = mean(sel(s,ref,"clean")-c for s,c in zip(seeds,clean))
            minus = [sel(s,r,"minus50") for s in seeds]
            plus = [sel(s,r,"plus50") for s in seeds]
            sides = list(map(min,minus,plus))
            ranked.append(dict(R=r,clean_pct=mean(clean),clean_change_pp=-drop,
                               minus50_pct=mean(minus),plus50_pct=mean(plus),
                               worst_side_pct=mean(sides),
                               worst_side_sd_pp=stdev(sides) if len(seeds)>1 else "",
                               feasible=drop<=rule["max_clean_drop_pp"]))
        from .followup import choose
        candidates_for_rule = [dict(R=r["R"], drop_pp=-r["clean_change_pp"], W_pct=r["worst_side_pct"])
                               for r in ranked]
        selected = choose(candidates_for_rule, rule["max_clean_drop_pp"], rule["tie_margin_pp"])
        return selected, ranked

    selected, ranks = rank(SEEDS)
    per_seed = [dict(seed=s,selected_R=rank((s,))[0]) for s in SEEDS]
    source_test = []
    for row in ranks:
        radius = row["R"]
        test = {"R": radius}
        for metric in ("mAP50", "mAP50_95"):
            scores = {v: [pct(pds[radius,seed,"selection",v],metric) for seed in SEEDS]
                      for v in ("clean","minus50","plus50")}
            scores["worst_side"] = list(map(min, scores["minus50"], scores["plus50"]))
            for view, values in scores.items():
                stats(row, f"{metric}_{view}_pct", values)
            row[metric+"_drop_pp"] = mean(pct(pds[ref,seed,"selection","clean"],metric)
                                            for seed in SEEDS) - mean(scores["clean"])
            held = [pct(pds[radius,seed,"target","domain1_test"],metric) for seed in SEEDS]
            test[f"mean_{metric}_pct"] = mean(held)
            test[f"sd_{metric}_pp"] = stdev(held)
        source_test.append(test)
    write(out,"pdsxray_range_selection.csv",ranks)
    write(out,"pdsxray_seed_choices.csv",per_seed)
    write(out,"pdsxray_source_test.csv",source_test)
    paired = []
    for domain in (2,3):
        for r in candidates:
            row={"domain":domain,"R":r}
            for metric in ("mAP50","mAP50_95"):
                def score(range_, seed, changed=False):
                    view = f"domain{domain}" + ("_pds" if changed else "")
                    return pct(pds[range_,seed,"target",view],metric)
                orig = [score(r,s) for s in SEEDS]
                changed = [score(r,s,True) for s in SEEDS]
                g = [c-o for o,c in zip(orig,changed)]
                b = [a-(score(ref,s,True)-score(ref,s)) for s,a in zip(SEEDS,g)]
                for suffix, values in (("original_pct",orig),("changed_pct",changed),
                                       ("change_pp",g),("benefit_pp",b)):
                    stats(row,f"{metric}_{suffix}",values)
            paired.append(row)
    write(out,"pdsxray_paired_effects.csv",paired)

    baseline = unique((row for row in pds_rows if row["arm"] == "basepds"),
                      lambda row: (int(row["seed"]), row["role"], row["view"]))
    seed100_effects = []
    for domain, expected in ((2, "13.83"), (3, "7.85")):
        views = (f"domain{domain}", f"domain{domain}_pds")
        base = [baseline[100, "target", view] for view in views]
        full = [pds[selected, 100, "target", view] for view in views]
        if len({row["images"] for row in base + full}) != 1:
            raise ValueError(f"unmatched image counts for PDSXray domain {domain}")
        base_change = pct(base[1]) - pct(base[0])
        full_change = pct(full[1]) - pct(full[0])
        mitigation = full_change - base_change
        require_round(mitigation, expected)
        seed100_effects.append(dict(
            domain=domain, R=selected, seed=100, image_pairs=int(base[0]["images"]),
            base_original_mAP50_pct=pct(base[0]), base_changed_mAP50_pct=pct(base[1]),
            full_original_mAP50_pct=pct(full[0]), full_changed_mAP50_pct=pct(full[1]),
            base_change_pp=base_change, full_change_pp=full_change,
            mitigation_vs_base_pp=mitigation,
        ))
        row = seed100_effects[-1]
        for name, pair in (("base", base), ("full", full)):
            original, changed = [pct(x,"mAP50_95") for x in pair]
            row[name+"_original_mAP50_95_pct"] = original
            row[name+"_changed_mAP50_95_pct"] = changed
            row[name+"_mAP50_95_change_pp"] = changed-original
        row["mAP50_95_mitigation_vs_base_pp"] = row["full_mAP50_95_change_pp"]-row["base_mAP50_95_change_pp"]
    write(out, "pdsxray_seed100_full_vs_base.csv", seed100_effects)

    increments = []
    for domain in (2,3):
        view = f"domain{domain}"
        for metric in ("mAP50", "mAP50_95"):
            differences = []
            for seed in SEEDS:
                changes = {}
                for radius in (20,40):
                    original = pct(pds[radius,seed,"target",view],metric)
                    changed = pct(pds[radius,seed,"target",view+"_pds"],metric)
                    changes[radius] = changed-original
                differences.append(changes[40]-changes[20])
            row = dict(domain=domain,metric=metric)
            row.update({f"seed_{seed}_pp":v for seed,v in zip(SEEDS,differences)})
            stats(row,"increment_pp",differences)
            increments.append(row)
    write(out,"pdsxray_C4_vs_A20.csv",increments)

    draws = unique(read("pdsxray_seed100_bootstrap_draws.csv"),
                   lambda x:(int(x["domain"]),x["arm"],int(x["replicate"])))
    expected_keys = {(d,a,i) for d in (2,3) for a in ("basepds","c3pds","a20pds","c4pds") for i in range(1000)}
    if set(draws) != expected_keys:
        raise ValueError("Incomplete or unexpected paired bootstrap archive")
    summary = unique(read("pdsxray_seed100_bootstrap_summary.csv"),
                     lambda x:(int(x["domain"]),x["arm"]))
    for reference,filename in (("c3pds","pdsxray_seed100_paired_intervals.csv"),
                               ("basepds","pdsxray_seed100_intervals_vs_base.csv")):
        ci = []
        for domain in (2,3):
            row = dict(domain=domain,seed=100,reference=reference)
            for key,prefix in (("50",""),("95","mAP50_95_")):
                field = "G"+key
                # Both configurations use exactly the same pair indices in each replicate.
                samples = [float(draws[domain,"c4pds",i][field])-float(draws[domain,reference,i][field])
                           for i in range(1000)]
                lo,hi = quantile(samples,.025),quantile(samples,.975)
                full = summary[domain,"c4pds"]
                if reference == "c3pds":
                    for v,side in ((lo,"low"),(hi,"high")):
                        if not math.isclose(v,float(full[f"B{key}_CI_{side}"]),abs_tol=1e-8):
                            raise ValueError("Archived interval mismatch")
                row[prefix+"benefit_pp"] = float(full[field+"_pp"])-float(summary[domain,reference][field+"_pp"])
                row[prefix+"ci95_low"] = lo
                row[prefix+"ci95_high"] = hi
            ci.append(row)
        write(out,filename,ci)

    coverage = []
    shares = []
    for dataset in ("opixray","pdsxray"):
        bins = [r for r in read(dataset+"_hue_histogram.csv") if r["cv_bin"]]
        if [int(r["cv_bin"]) for r in bins] != list(range(180)):
            raise ValueError("Incomplete OpenCV hue histogram")
        total = sum(int(r["cv_count"]) for r in bins)
        for alpha in (.015, .05, .1111):
            for band, indices in (("all", range(180)), ("orange", range(10, 30))):
                n = sum(int(bins[h]["cv_count"]) for h in indices)
                limited = sum(int(bins[h]["cv_count"]) for h in indices if 2 * alpha * h <= 2)
                shares.append(dict(dataset=dataset, band=band, alpha=alpha, pixels=n,
                                   limited_pixels=limited, F2_pct=100 * limited / n))
        cumulative = 0
        for r in bins:
            cumulative += int(r["cv_count"])
            coverage.append(dict(dataset=dataset,hsv_h=0.05,half_width_deg=int(r["cv_bin"])/10,
                                 cumulative_pct=100*cumulative/total))
    write(out, "hue_coverage.csv", shares)
    write(out, "figure5c_continuous_displacement.csv", coverage)

    c3, c4 = [mean(ap(a,s,-50) for s in SEEDS) for a in ("C3","C4")]
    cost=mean(ap("C4",s,0)-ap("C3",s,0) for s in SEEDS)
    for v,e in [(c3,"51.39"),(c4,"86.59"),(cost,"-0.86")]:
        require_round(v,e)
    for row,e in zip(ranks,("53.85","59.05","65.60","66.81")):
        require_round(row["worst_side_pct"],e)
    if selected!=60 or any(r["selected_R"]!=60 for r in per_seed):
        raise ValueError("range selection failed")
    for domain,e in [(2,"7.32"),(3,"3.33")]:
        row=next(r for r in paired if (r["domain"],r["R"])==(domain,40))
        require_round(row["mAP50_benefit_pp_mean"],e)
    from . import analysis, followup
    validation = followup.analyze(ROOT / "results", out)
    reproduce_extension(out, validation)
    source, _, sensitivity = analysis.analyze(ROOT / "results", out, rule)
    choices = [r["selected_R"] for r in sensitivity
               if r["epsilon_pp"] == rule["max_clean_drop_pp"] and r["tau_pp"] == rule["tie_margin_pp"]]
    if choices != [selected] * 8:
        raise ValueError("Validation selection mismatch")
    for row in source:
        if row["sample"] == "full" and row["arm"] != "Base":
            if row["split"] == "val":
                ref_row = next(x for x in ranks if x["R"] == row["R"])
                check = ref_row[row["metric"] + "_worst_side_pct_mean"]
            else:
                ref_row = next(x for x in source_test if x["R"] == row["R"])
                check = ref_row["mean_" + row["metric"] + "_pct"]
            value = row["minimum_pct_mean"] if row["split"] == "val" else row["clean_pct_mean"]
            if abs(value - check) > 1e-6:
                raise ValueError("Inconsistent archived Domain 1 results")
    lows = {r["arm"]: r["worst_side_pct_mean"] for r in o}
    require_round(lows["Base"], "8.60")
    require_round(lows["C4"], "86.35")
    print(f"OPIXray mean lower-side mAP50: Base {lows['Base']:.2f}%, C4 {lows['C4']:.2f}%")
    print(f"PDSXray validation: R={selected} degrees, unchanged after duplicate exclusion")
    print(f"Recomputed tables: {out}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("outputs"))
    main(parser.parse_args().out)
