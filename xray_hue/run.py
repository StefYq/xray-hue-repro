
"""Training and official Ultralytics evaluation for the manuscript protocols."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CONFIG=json.loads((ROOT/"configs/experiments.json").read_text(encoding="utf-8"))
DETECTORS=("YOLO11n","YOLOv8n","RT-DETR-L")


def train_args(a):
    recipe=CONFIG["arms"][a.arm]
    if a.detector=="RT-DETR-L":
        if a.dataset!="opixray" or a.seed!=100 or a.arm not in ("Base","C3","C4"):
            raise ValueError("RT-DETR-L paper protocol: OPIXray, seed 100, Base/C3/C4")
        options=json.loads((ROOT/"configs/rtdetr_train.json").read_text(encoding="utf-8"))
        options["batch"]=32
    else:
        if a.detector=="YOLOv8n" and (a.dataset!="opixray" or a.seed!=100 or a.arm not in ("Base","C3","C4")):
            raise ValueError("YOLOv8n paper protocol: OPIXray, seed 100, Base/C3/C4")
        if a.arm=="A60" and a.dataset!="pdsxray":
            raise ValueError("A60 belongs to PDSXray")
        if a.dataset=="pdsxray" and a.arm not in ("Base","C3","A20","C4","A60"):
            raise ValueError("PDSXray paper protocol: YOLO11n with Base/C3/A20/C4/A60")
        if a.arm in ("C2","HighMultiplicative") and a.seed!=100:
            raise ValueError("The secondary OPIXray controls use seed 100")
        options=CONFIG["yolo_train"].copy()
        if (a.arm in ("A60", "BaseHue40", "C4NoGain", "C4NoNoise")
                or (a.dataset == "pdsxray" and a.arm == "Base" and a.seed != 100)
                or (a.arm in ("C3NoGain", "C3NoNoise") and a.seed != 100)
                or (a.dataset == "pdsxray" and a.arm == "A20" and a.seed != 100)):
            options.update(max_det=300,conf=.001,iou=.7)
    return dict(options,seed=a.seed,hsv_h=recipe["hsv_h"],device=a.device,data=str(a.data.resolve()),
                project=str(a.out.resolve().parent),name=a.out.name,exist_ok=False)


def val_args(a):
    if a.dataset=="pdsxray" and a.detector!="YOLO11n":
        raise ValueError("PDSXray official protocol uses YOLO11n")
    return dict(CONFIG["validation"],data=str(a.data.resolve()),device=a.device,
                split=a.split,rect=a.detector!="RT-DETR-L",
                batch=32 if a.dataset=="pdsxray" else 16,workers=4,plots=False)


def run_train(a,model,options):
    from .augmentations import inject_robust_aug
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.models.yolo.detect import DetectionTrainer

    parent=RTDETRTrainer if a.detector=="RT-DETR-L" else DetectionTrainer
    recipe=CONFIG["arms"][a.arm]
    params=CONFIG["augmentation"]
    expected=[name for name,key in [("ChannelGain","gain_p"),("LowDoseNoise","noise_p"),
                                   ("AdditiveHue","hue_add_deg")] if recipe[key]>0]

    class Map50Trainer(parent):
        def build_dataset(self, img_path, mode="train", batch=None):
            dataset=super().build_dataset(img_path,mode,batch)
            if mode=="train" and expected:
                info=inject_robust_aug(dataset,gain_p=recipe["gain_p"],gain_range=params["gain_range"],
                    noise_p=recipe["noise_p"],noise_gain_min=params["noise_gain_min"],
                    hue_add_p=params["hue_probability"] if recipe["hue_add_deg"] else 0.0,
                    hue_add_deg=recipe["hue_add_deg"],seed=params["injector_seed"])
                if not info.get("injected") or info["added"]!=expected:
                    raise RuntimeError(f"Unexpected augmentation injection: {info}")
            return dataset

        def get_validator(self):
            validator=super().get_validator()
            original=validator.get_stats
            def map50_stats():
                result=dict(original())
                result["fitness"]=float(result["metrics/mAP50(B)"])
                return result
            validator.get_stats=map50_stats
            return validator

    def at_start(t):
        t.stopper.patience=float("inf")
        chain=[type(x).__name__ for x in t.train_loader.dataset.transforms.transforms]
        if chain[-len(expected)-1:]!=expected+["Format"]:
            raise RuntimeError(f"Unexpected transform order: {chain}")
        print("Initial transform chain:", chain, flush=True)

    if a.out.exists():
        raise FileExistsError(a.out)
    model.add_callback("on_train_start",at_start)
    model.train(trainer=Map50Trainer,**options)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    actions=p.add_subparsers(dest="action",required=True)
    for action in ("train","val"):
        q=actions.add_parser(action)
        q.add_argument("--detector",choices=DETECTORS,required=True)
        q.add_argument("--dataset",choices=("opixray","pdsxray"),required=True)
        q.add_argument("--data",type=Path,required=True)
        q.add_argument("--weights",type=Path,required=True)
        q.add_argument("--out",type=Path,required=True)
        q.add_argument("--device",default="0")
        q.add_argument("--dry-run",action="store_true")
        if action=="train":
            q.add_argument("--arm",choices=tuple(CONFIG["arms"]),required=True)
            q.add_argument("--seed",type=int,choices=CONFIG["seeds"],required=True)
        else:
            q.add_argument("--split",choices=("val","test"),default="val")
    a=p.parse_args()
    options=train_args(a) if a.action=="train" else val_args(a)
    if a.dry_run:
        plan = dict(action=a.action, detector=a.detector, dataset=a.dataset, settings=options)
        if a.action == "train":
            plan.update(arm=a.arm, recipe=CONFIG["arms"][a.arm], augmentation=CONFIG["augmentation"])
        print(json.dumps(plan, indent=2))
        return
    if not a.weights.is_file() or not a.data.is_file():
        p.error("provide existing data YAML and checkpoint files")
    os.environ.setdefault("YOLO_AUTOINSTALL","false")
    import ultralytics
    from ultralytics import YOLO, RTDETR
    if ultralytics.__version__!=CONFIG["ultralytics"]:
        raise RuntimeError(f"Requires Ultralytics {CONFIG['ultralytics']}; found {ultralytics.__version__}")
    family=RTDETR if a.detector=="RT-DETR-L" else YOLO
    model=family(str(a.weights.resolve()))
    if a.action=="train":
        run_train(a,model,options)
        return
    a.out.parent.mkdir(exist_ok=True,parents=True)
    options.update(project=str(a.out.resolve().parent),name=a.out.stem+"_val",exist_ok=False)
    if a.out.exists():
        raise FileExistsError(a.out)
    result=model.val(**options)
    report={"mAP50":float(result.box.map50),"mAP50_95":float(result.box.map),
            "weight_sha256":sha256(a.weights.read_bytes()).hexdigest(),
            "ultralytics":ultralytics.__version__,"args":options}
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
