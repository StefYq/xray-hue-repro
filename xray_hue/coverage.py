
"""Recompute the training-image hue histogram and representative displacement."""
import argparse
from collections import Counter
import csv
from pathlib import Path

BANDS=(0,20,60,100,140,180,260,320,360)
COEFFICIENTS=(.015,.05,.1111)


def calculate(path):
    import cv2
    import numpy as np
    from PIL import Image
    bins=Counter()
    for image in sorted(path.iterdir()):
        if image.suffix.lower() not in (".png",".jpg",".jpeg"):
            continue
        with Image.open(image) as original:
            rgb=np.asarray(original.convert("RGB"))
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        counts=np.bincount(hsv[:,:,0][hsv[:,:,1]>=40],minlength=180)
        bins.update({i:int(count) for i,count in enumerate(counts) if count})
    if not bins:
        raise ValueError("No pixels met the saturation threshold")
    return bins


def report(bins):
    total=sum(bins.values())
    for low,high in zip(BANDS,BANDS[1:]):
        band=range(low//2,high//2)
        count=sum(bins[i] for i in band)
        if count==0:
            continue
        cum=0
        for i in band:
            cum+=bins[i]
            if 2*cum>=count+1:
                h=i
                break
        for coefficient in COEFFICIENTS:
            yield [low,high,count,100*count/total,2*h,coefficient,
                   2*h*coefficient,2*(int(h*(1-coefficient))-h),
                   2*(int(h*(1+coefficient))-h)]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",required=True,type=Path,help="Prepared images/train directory")
    p.add_argument("--out",required=True,type=Path,help="New CSV output path")
    a=p.parse_args()
    bins=calculate(a.images)
    with a.out.open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["low_deg","high_deg","pixels","share_pct","median_deg","hsv_h",
                    "continuous_halfwidth_deg","quantized_minus_deg","quantized_plus_deg"])
        w.writerows(report(bins))
