
"""Plot the archived OPIXray response and the PDSXray source/target results."""
import argparse
import csv
from pathlib import Path
from .reproduce import ARMS, main as tables


def rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def main(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tables(out)
    colors = {"Base": "#515D6C", "BaseHue40": "#B55019", "C3": "#245F99",
              "A20": "#744C8D", "C4": "#007C70", "A60": "#B55019"}
    styles = {"Base": "--", "BaseHue40": ":", "C3": "-", "A20": "-.", "C4": "-"}
    curve = rows(out / "table_S3_opixray_11_angles.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.35), layout="constrained")
    for ax, metric, top in zip(axes, ("mAP50", "mAP50_95"), (100, 50)):
        for arm in ARMS:
            group = [r for r in curve if r["arm"] == arm]
            x = [int(r["angle_deg"]) for r in group]
            y = [float(r[metric + "_pct_mean"]) for r in group]
            sd = [float(r[metric + "_pct_sd"]) for r in group]
            ax.plot(x, y, label=arm, color=colors[arm], linestyle=styles[arm],
                    marker="o", markersize=3)
            ax.fill_between(x, [m-e for m,e in zip(y,sd)], [m+e for m,e in zip(y,sd)],
                            alpha=.125, linewidth=0, color=colors[arm])
        ax.set(xlabel="Test hue offset (degrees)", ylabel=metric.replace("_", "–") + " (%)",
               xticks=x, ylim=(0, top))
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=.3)
    axes[0].legend(ncol=2, fontsize=8, loc="lower center")
    fig.savefig(out / "opixray_response.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    source = [r for r in rows(out / "pds_domain1.csv")
              if r["sample"] == "full" and r["metric"] == "mAP50" and r["R"]]
    for ax, field, title in zip(axes[0], ("minimum", "clean"),
                                ("(a) Lower score at ±50°", "(b) Original images")):
        for split, color in (("val", "#677481"), ("test", "#245F99")):
            group = [r for r in source if r["split"] == split]
            x = [int(r["R"]) for r in group]
            y = [float(r[field + "_pct_mean"]) for r in group]
            ax.errorbar(x, y, yerr=[float(r[field + "_pct_sd"]) for r in group],
                        label="Validation" if split == "val" else "Test", color=color,
                        capsize=3, fmt="o-" if split == "test" else "s--")
            if split == "test":
                for i in range(1, len(x)):
                    ax.annotate(f"{y[i]-y[i-1]:+.2f}", ((x[i]+x[i-1])/2, (y[i]+y[i-1])/2),
                                xytext=(0, -14), textcoords="offset points",
                                ha="center", color=color, fontsize=8)
        ax.set(title=title, xlabel="Half-width (degrees)", ylabel="Domain 1 mAP50 (%)", xticks=x)
        ax.margins(y=.17)
        ax.grid(axis="y", alpha=.25)
        ax.legend(fontsize=8)
    ax = axes[1, 0]
    choices = rows(out / "pds_epsilon.csv")
    groups = list(dict.fromkeys(r["group"] for r in choices))
    eps = sorted({float(r["epsilon_pp"]) for r in choices})
    matrix = [[int(r["selected_R"]) for r in choices if r["group"] == g] for g in groups]
    ax.imshow(matrix, cmap="Blues", vmin=20, vmax=76, aspect="auto")
    for i, line in enumerate(matrix):
        for j, value in enumerate(line):
            ax.text(j, i, f"{value}°", ha="center", va="center", fontsize=9,
                    color="white" if value >= 60 else "black")
    ax.set_xticks(range(len(eps)), [f"{e:g}" for e in eps])
    ax.set_yticks(range(len(groups)), ["Mean", *groups[1:]])
    ax.set(title="(c) Selected half-width at τ = 0.50 pp", xlabel="Allowed clean loss (pp)")
    ax = axes[1, 1]
    effects = rows(out / "pds_targets.csv")
    arms = ["Base", "C3", "A20", "C4", "A60"]
    for i, arm in enumerate(arms):
        group = [r for r in effects if r["arm"] == arm and r["metric"] == "mAP50"]
        ax.errorbar([int(r["domain"][-1]) + (i-2)*.13 for r in group],
                    [float(r["G_pp_mean"]) for r in group], yerr=[float(r["G_pp_sd"]) for r in group],
                    fmt="o", label=arm, color=colors[arm], capsize=3)
    ax.set(title="(d) Recolored minus original", ylabel="Change in mAP50 (pp)",
           xlabel="Target domain", xticks=[2,3])
    ax.axhline(0, color="#515D6C", linewidth=.8, linestyle="--")
    ax.legend(ncol=2, fontsize=8, loc="lower right")
    fig.savefig(out / "pdsxray_selection_and_pairs.pdf")
    plt.close(fig)
    cross=rows(out/"opixray_cross_detector.csv")
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.7),sharey=True,layout="constrained")
    for ax,detector in zip(axes,("YOLO11n","YOLOv8n","RT-DETR-L")):
        for arm in ("Base","C3","C4"):
            points=[r for r in cross if r["arm"]==arm and r["detector"]==detector]
            ax.plot([int(r["angle_deg"]) for r in points],[float(r["mAP50_pct"]) for r in points],
                    label=arm,color=colors[arm],linestyle=styles[arm],marker="o",markersize=2)
        ax.set(title=detector,xlabel="Test hue offset (degrees)",xticks=[-50,-25,0,25,50],ylim=(0,100))
        ax.grid(axis="y",alpha=.3)
    axes[0].set_ylabel("mAP50 (%)")
    axes[-1].legend(loc="lower right")
    fig.savefig(out/"opixray_cross_detector.pdf")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("outputs"))
    main(p.parse_args().out)
