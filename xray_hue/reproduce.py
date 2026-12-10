
"""Recompute the manuscript's main tables from archived official results."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import math

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (100, 123, 2026)
ARMS = ("Base", "C3", "A20", "C4")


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


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    config = json.loads((ROOT/"configs/experiments.json").read_text(encoding="utf-8"))
    rule = config["selection"]
    opix = unique(read("opixray_official.csv"),
                  lambda x: (x["detector"],x["arm"],int(x["seed"]),x["variant"]))
    angles = list(range(-50,51,10))

    def view(a):
        if not a:
            return "clean"
        return ("holdout_hue_" if abs(a)==40 else "color_hue_")+("minus" if a<0 else "plus")+str(abs(a))

    def ap(arm,s,a,metric="mAP50",detector="YOLO11n"):
        return pct(opix[detector,arm,s,view(a)],metric)

    o = []
    curves = []
    for arm in ARMS:
        clean = [ap(arm,s,0) for s in SEEDS]
        worst = [min(ap(arm,s,-50),ap(arm,s,50)) for s in SEEDS]
        summary = {"arm":arm}
        stats(summary,"clean_pct",clean)
        stats(summary,"worst_side_pct",worst)
        stats(summary,"worst_side_loss_pp",[a-b for a,b in zip(clean,worst)])
        o.append(summary)
        for angle in angles:
            row = {"arm":arm,"angle_deg":angle}
            for metric in ("mAP50","mAP50_95"):
                scores = [ap(arm,s,angle,metric) for s in SEEDS]
                stats(row,metric+"_pct",scores)
                if metric=="mAP50":
                    stats(row,"loss_vs_clean_pp",[a-b for a,b in zip(clean,scores)])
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
             loss_vs_clean_pp=ap(a,100,0,detector=d)-ap(a,100,i,detector=d))
        for d in ("YOLO11n","YOLOv8n","RT-DETR-L") for a in ("Base","C3","C4") for i in angles
    ])

    pds_rows = read("pdsxray_official.csv")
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
        best = max(r["worst_side_pct"] for r in ranked if r["feasible"])
        selected = min(r["R"] for r in ranked
                       if r["feasible"] and best-r["worst_side_pct"]<=rule["tie_margin_pp"])
        return selected, ranked

    selected, ranks = rank(SEEDS)
    per_seed = [dict(seed=s,selected_R=rank((s,))[0]) for s in SEEDS]
    write(out,"pdsxray_range_selection.csv",ranks)
    write(out,"pdsxray_seed_choices.csv",per_seed)
    write(out,"pdsxray_source_test.csv",[
        dict(R=r,mean_mAP50_pct=mean(pct(pds[r,seed,"target","domain1_test"]) for seed in SEEDS))
        for r in candidates
    ])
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
    for domain, expected in ((2, "11.68"), (3, "8.56")):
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
            domain=domain, seed=100, image_pairs=int(base[0]["images"]),
            base_original_mAP50_pct=pct(base[0]), base_changed_mAP50_pct=pct(base[1]),
            full_original_mAP50_pct=pct(full[0]), full_changed_mAP50_pct=pct(full[1]),
            base_change_pp=base_change, full_change_pp=full_change,
            mitigation_vs_base_pp=mitigation,
        ))
    write(out, "pdsxray_seed100_full_vs_base.csv", seed100_effects)

    draws=defaultdict(list)
    ids=defaultdict(set)
    for r in read("pdsxray_seed100_bootstrap_draws.csv"):
        k=int(r["domain"]),r["arm"]
        index=int(r["replicate"])
        if index in ids[k]:
            raise ValueError(f"duplicate bootstrap draw {k} {index}")
        ids[k].add(index)
        draws[k].append(float(r["B50"]))
    ci=[]
    for r in read("pdsxray_seed100_bootstrap_summary.csv"):
        domain,arm=int(r["domain"]),r["arm"]
        if arm!="c4pds":
            continue
        samples=draws[domain,arm]
        if len(samples)!=1000:
            raise ValueError("incomplete archive of bootstrap draws")
        lo,hi=quantile(samples,.025),quantile(samples,.975)
        for calc,col in [(lo,"B50_CI_low"),(hi,"B50_CI_high")]:
            if not math.isclose(calc,float(r[col]),abs_tol=1e-8):
                raise ValueError("bootstrap draw and recorded interval differ")
        ci.append(dict(domain=domain,seed=100,benefit_pp=float(r["B50_pp"]),ci95_low=lo,ci95_high=hi))
    write(out,"pdsxray_seed100_paired_intervals.csv",ci)

    c3, c4 = [mean(ap(a,s,-50) for s in SEEDS) for a in ("C3","C4")]
    cost=mean(ap("C4",s,0)-ap("C3",s,0) for s in SEEDS)
    for v,e in [(c3,"51.39"),(c4,"86.59"),(cost,"-0.86")]:
        require_round(v,e)
    for row,e in zip(ranks,("53.85","59.05","65.60")):
        require_round(row["worst_side_pct"],e)
    if selected!=40 or any(r["selected_R"]!=40 for r in per_seed):
        raise ValueError("range selection failed")
    for domain,e in [(2,"7.32"),(3,"3.33")]:
        row=next(r for r in paired if (r["domain"],r["R"])==(domain,40))
        require_round(row["mAP50_benefit_pp_mean"],e)
    print(f"OPIXray -50 degrees: C3 {c3:.2f}%, C4 {c4:.2f}%; clean change {cost:+.2f} pp")
    print("PDSXray selected R: 40 degrees (all three seeds and pooled)")
    print("PDSXray target losses mitigated: 7.32 pp (domain 2), 3.33 pp (domain 3)")
    print(f"Recomputed tables: {out}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("outputs"))
    main(parser.parse_args().out)
