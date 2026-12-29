
"""Build exact split layouts and controlled hue views from public datasets."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OPIX=json.loads((ROOT/"configs/experiments.json").read_text(encoding="utf-8"))["opixray_classes"]
PDS=["knife","lighter","smallelectronicequipmen","drinkbottle","pressure","powerbank",
     "umbrella","glassbottle","scissor","laptop"]


def read(name):
    with (ROOT/"data"/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked_image(src, expected, dst):
    if digest(src)!=expected:
        raise ValueError(f"Image hash mismatch: {src}")
    dst.parent.mkdir(exist_ok=True,parents=True)
    try:
        os.link(src,dst)
    except OSError:
        copyfile(src,dst)


def label_bytes(src, expected):
    raw=src.read_bytes()
    if digest(src)==expected:
        return raw
    normalized=raw.replace(b"\r\n",b"\n")
    if sha256(normalized).hexdigest()!=expected:
        raise ValueError(f"Label hash mismatch: {src}")
    return normalized


def write_label(dst,data):
    dst.parent.mkdir(exist_ok=True,parents=True)
    dst.write_bytes(data)


def yolo_annotation(src,width,height):
    rows=[]
    for line in src.read_text(encoding="utf-8",errors="replace").splitlines():
        fields=line.split()
        if len(fields)<6:
            continue
        cls=OPIX.index(fields[1])
        x1,y1,x2,y2=map(float,fields[2:6])
        x1,x2=(max(0.0,min(width-1.0,x)) for x in (x1,x2))
        y1,y2=(max(0.0,min(height-1.0,y)) for y in (y1,y2))
        if x2>x1 and y2>y1:
            rows.append(f"{cls} {(x1+x2)/2.0/width:.8f} {(y1+y2)/2.0/height:.8f} "
                        f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
    return ("\n".join(rows)+("\n" if rows else "")).encode("utf-8")


def yaml(folder, name, splits, classes):
    obj={"path":folder.resolve().as_posix(), **splits, "names":classes}
    # JSON is valid YAML and avoids quoting paths incorrectly.
    (folder/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def opix(source,out):
    for r in read("opixray_split.csv"):
        dst_img=out/r["image"]
        original="test" if r["split"]=="test" else "train"
        image=source/original/f"{original}_image"/dst_img.name
        annotation=source/original/f"{original}_annotation"/Path(r["label"]).name
        with Image.open(image) as im:
            data=yolo_annotation(annotation,im.width,im.height)
        if sha256(data).hexdigest()!=r["label_sha256"]:
            raise ValueError(f"Converted label hash mismatch: {annotation}")
        checked_image(image,r["image_sha256"],dst_img)
        write_label(out/r["label"],data)
    yaml(out,"train.yaml",{"train":"images/train","val":"images/val","test":"images/test"},OPIX)


def pds(source,out):
    for name in ("pdsxray_source_split.csv","pdsxray_target_files.csv"):
        for r in read(name):
            split={"domain1_test":"test"}.get(r["set"],r["set"])
            image,label=source/r["image"],source/r["label"]
            checked_image(image,r["image_sha256"],out/"images"/split/image.name)
            write_label(out/"labels"/split/label.name,label_bytes(label,r["label_sha256"]))
    # The 681 additional originals are used only for the Domain 2 coverage check.
    for r in read("domain2_unmatched.csv"):
        image, label = source / r["image"], source / r["label"]
        checked_image(image, r["image_sha256"], out / "images/domain2_unmatched" / image.name)
        write_label(out / "labels/domain2_unmatched" / label.name, label_bytes(label, r["label_sha256"]))
    full = ["images/domain2", "images/domain2_unmatched"]
    yaml(out, "domain2_all.yaml", {"train": full, "val": full}, PDS)
    yaml(out,"train.yaml",{"train":"images/train","val":"images/val","test":"images/test"},PDS)
    for domain in ("domain2","domain2_pds","domain3","domain3_pds","test"):
        yaml(out,f"{domain}.yaml",{"train":f"images/{domain}","val":f"images/{domain}"},PDS)


def transform(source,output,angle):
    with Image.open(source) as im:
        h,s,v=im.convert("RGB").convert("HSV").split()
    shift=int(angle/360*255)
    h=h.point([(i+shift)%256 for i in range(256)])
    Image.merge("HSV",(h,s,v)).convert("RGB").save(output,format="PNG",compress_level=1)


def perturb(image, output, kind, index):
    """Single-view OPIXray stress test. Index is the zero-based sorted stem rank."""
    import numpy as np
    with Image.open(image) as src:
        rgb = np.asarray(src.convert("RGB"), dtype=np.float32)
    if kind == "gain":
        pixels = rgb * np.array([1.30, 1.0, .75], dtype=np.float32)
    elif kind == "noise":
        rng = np.random.default_rng(index)
        pixels = rng.poisson(rgb * .3).astype(np.float32) / .3
    else:
        raise ValueError(kind)
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(output, compress_level=1)


def excluded_stems(split):
    rows = read("pdsxray_source_split.csv")
    train = {r["image_sha256"] for r in rows if r["set"] == "train"}
    key = "domain1_test" if split == "test" else "val"
    return {Path(r["image"]).stem for r in rows if r["set"] == key and r["image_sha256"] in train}


def views(source, out, dataset, auxiliary=False):
    if dataset == "opixray":
        make_views(source, out, "test", 1776, range(-50, 51, 10), OPIX, auxiliary)
    else:
        for split, count in (("val", 489), ("test", 722)):
            make_views(source, out, split, count, (-50, 0, 50), PDS, False)


def make_views(source, out, split, expected, angles, classes, auxiliary):
    images = sorted((source / "images" / split).glob("*"), key=lambda p: p.stem)
    if len(images) != expected or len({p.stem for p in images}) != expected:
        raise ValueError(f"{split}: expected {expected} unique images, found {len(images)}")
    pds_source = classes == PDS
    prefix = "test_" if pds_source and split == "test" else ""
    excluded = excluded_stems(split) if pds_source else set()
    if pds_source and (len(excluded) != (6 if split == "val" else 2)
                       or not excluded.issubset({p.stem for p in images})):
        raise ValueError(f"Unexpected duplicate identities in {split}")
    variants = {"clean" if a == 0 else ("minus" if a < 0 else "plus") + str(abs(a)): a for a in angles}
    if auxiliary:
        variants.update(gain=None, noise=None)
    for variant, angle in variants.items():
        name = prefix + variant
        idir, ldir = out / "images" / name, out / "labels" / name
        idir.mkdir(parents=True)
        ldir.mkdir(parents=True)
        retained = []
        for index, image in enumerate(images):
            dest = idir / (image.name if angle == 0 else image.stem + ".png")
            if angle is None:
                perturb(image, dest, variant, index)
            elif angle:
                transform(image, dest, angle)
            else:
                try:
                    os.link(image, dest)
                except OSError:
                    copyfile(image, dest)
            label = image.stem + ".txt"
            copyfile(source / "labels" / split / label, ldir / label)
            if image.stem not in excluded:
                retained.append("./" + dest.relative_to(out).as_posix())
        yaml(out, name + ".yaml", dict.fromkeys(("train", "val", split), f"images/{name}"), classes)
        if excluded:
            listing = name + "_excluded.txt"
            (out / listing).write_text("\n".join(retained) + "\n", encoding="utf-8")
            yaml(out, name + "_excluded.yaml", dict.fromkeys(("train", "val", split), listing), classes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("split","views"))
    p.add_argument("--dataset",choices=("opixray","pdsxray"),required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--auxiliary", action="store_true", help="Also generate gain and noise tests for OPIXray")
    a=p.parse_args()
    if a.auxiliary and (a.action != "views" or a.dataset != "opixray"):
        p.error("--auxiliary requires views --dataset opixray")
    if a.out.exists():
        p.error("choose a new output directory")
    a.out.mkdir(parents=True)
    if a.action=="views":
        views(a.source,a.out,a.dataset,a.auxiliary)
    else:
        {"opixray":opix,"pdsxray":pds}[a.dataset](a.source,a.out)
