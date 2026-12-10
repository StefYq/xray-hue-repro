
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
    yaml(out,"train.yaml",{"train":"images/train","val":"images/val","test":"images/test"},PDS)
    for domain in ("domain2","domain2_pds","domain3","domain3_pds","test"):
        yaml(out,f"{domain}.yaml",{"train":f"images/{domain}","val":f"images/{domain}"},PDS)


def transform(source,output,angle):
    with Image.open(source) as im:
        h,s,v=im.convert("RGB").convert("HSV").split()
    shift=int(angle/360*255)
    h=h.point([(i+shift)%256 for i in range(256)])
    Image.merge("HSV",(h,s,v)).convert("RGB").save(output,format="PNG",compress_level=1)


def views(source,out,dataset):
    split,angles,classes=("test",range(-50,51,10),OPIX) if dataset=="opixray" else ("val",(-50,0,50),PDS)
    images=sorted((source/"images"/split).glob("*"))
    expected=1776 if dataset=="opixray" else 489
    if len(images)!=expected:
        raise ValueError(f"{split}: expected {expected} images, found {len(images)}")
    for angle in angles:
        name="clean" if angle==0 else ("minus" if angle<0 else "plus")+str(abs(angle))
        idir,ldir=out/"images"/name,out/"labels"/name
        idir.mkdir(exist_ok=True,parents=True)
        ldir.mkdir(exist_ok=True,parents=True)
        for image in images:
            if angle:
                transform(image,idir/(image.stem+".png"),angle)
            else:
                try:
                    os.link(image,idir/image.name)
                except OSError:
                    copyfile(image,idir/image.name)
            label=image.stem+".txt"
            copyfile(source/"labels"/split/label,ldir/label)
        yaml(out,name+".yaml",{"train":f"images/{name}","val":f"images/{name}"},classes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("split","views"))
    p.add_argument("--dataset",choices=("opixray","pdsxray"),required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("choose a new output directory")
    a.out.mkdir(parents=True)
    if a.action=="views":
        views(a.source,a.out,a.dataset)
    else:
        {"opixray":opix,"pdsxray":pds}[a.dataset](a.source,a.out)
