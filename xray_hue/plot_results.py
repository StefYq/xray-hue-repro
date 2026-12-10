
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
    colors={"Base":"#515D6C","C3":"#245F99","A20":"#744C8D","C4":"#007C70"}
    styles={"Base":"--","C3":"-","A20":"-.","C4":"-"}
    curve=rows(out/"table_S3_opixray_11_angles.csv")
    fig,ax=plt.subplots(figsize=(6.1,3.13),layout="constrained")
    for arm in ARMS:
        group=[r for r in curve if r["arm"]==arm]
        x=[int(r["angle_deg"]) for r in group]
        y=[float(r["mAP50_pct_mean"]) for r in group]
        sd=[float(r["mAP50_pct_sd"]) for r in group]
        ax.plot(x,y,label=arm,color=colors[arm],linestyle=styles[arm],marker="o",markersize=3)
        ax.fill_between(x,[m-e for m,e in zip(y,sd)],[m+e for m,e in zip(y,sd)],
                        alpha=.125,linewidth=0,color=colors[arm])
    ax.set(xlabel="Test hue offset (degrees)",ylabel="mAP50 (%)",xticks=x,ylim=(0,100))
    ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,1))
    ax.grid(axis="y",alpha=.3)
    fig.savefig(out/"opixray_response.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(6.3,2.8),layout="constrained")
    ranks=rows(out/"pdsxray_range_selection.csv")
    effects=rows(out/"pdsxray_paired_effects.csv")
    for i,arm in enumerate(ARMS[1:]):
        source=ranks[i]
        axes[0].errorbar(int(source["R"]),float(source["worst_side_pct"]),
                         yerr=float(source["worst_side_sd_pp"]),fmt="o",color=colors[arm],capsize=3)
        target=[r for r in effects if int(r["R"])==int(source["R"])]
        axes[1].errorbar([int(r["domain"])+(i-1)*.13 for r in target],
                         [float(r["mAP50_change_pp_mean"]) for r in target],
                         yerr=[float(r["mAP50_change_pp_sd"]) for r in target],
                         fmt="o",label=arm,color=colors[arm],capsize=3)
    axes[0].set(xlabel="Training half-range (degrees)",ylabel="Source worst-side mAP50 (%)",xticks=[0,20,40])
    axes[1].set(xlabel="Target domain",ylabel="Paired mAP50 change (pp)",xticks=[2,3])
    axes[1].axhline(0,color="#515D6C",linewidth=.8,linestyle="--")
    axes[1].legend(ncol=3)
    for ax in axes:
        ax.grid(axis="y",alpha=.3)
    fig.savefig(out/"pdsxray_selection_and_pairs.pdf")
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
