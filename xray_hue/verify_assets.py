"""Verify release downloads without loading model objects or extracting ZIP files."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def verify_checkpoints(archive, version):
    with (DATA / "checkpoint_catalog.csv").open(encoding="utf-8", newline="") as f:
        indexed = {r["asset_path"]: r["sha256"] for r in csv.DictReader(f) if r["release"] == version}
    names = [name for name in archive.namelist() if name.endswith(".pt")]
    if not indexed or sorted(names) != sorted(indexed):
        raise ValueError("Unexpected checkpoint inventory")
    for name, sha in indexed.items():
        with archive.open(name) as stream:
            if digest(stream) != sha:
                raise ValueError(f"Checkpoint mismatch for {name}")
    print(f"Matched {len(indexed)} checkpoints against the evaluation catalog")


def verify_a60(archive):
    import numpy as np

    with (ROOT / "data/pdsxray_target_files.csv").open(encoding="utf-8", newline="") as f:
        inputs = list(csv.DictReader(f))
    with (DATA / "pdsxray_units.csv").open(encoding="utf-8", newline="") as f:
        official = {r["split"]: r for r in csv.DictReader(f)
                    if r["model"] == "A60" and r["seed"] == "100" and r["split"].startswith("domain")}
    for view, row in official.items():
        expected = sorted(Path(r["image"]).stem for r in inputs if r["set"] == view)
        with np.load(io.BytesIO(archive.read(f"a60pds_s100_{view}.npz")), allow_pickle=False) as d:
            if sorted(d["stems"]) != expected or len(expected) != int(row["images"]):
                raise ValueError(f"Unexpected image IDs in {view}")
            for field in ("target_cls", "conf", "tp", "pred_cls"):
                off = d[field + "_offsets"]
                if (len(off) != len(expected) + 1 or off[0] or off[-1] != len(d[field])
                        or np.any(np.diff(off) < 0)
                        or (field != "target_cls" and not np.array_equal(off, d["tp_offsets"]))):
                    raise ValueError(f"Invalid {field} offsets in {view}")
            # Independent AP check on stored true-positive matches, in capture order.
            # Tied confidences can be sorted differently across NumPy builds.
            order = np.argsort(-d["conf"])
            tp, pred = d["tp"][order], d["pred_cls"][order]
            grid = np.linspace(0, 1, 101)
            results = []
            for cls, count in zip(*np.unique(d["target_cls"], return_counts=True)):
                hits = tp[pred == cls].cumsum(axis=0)
                recall = hits / count
                precision = hits / np.arange(1, len(hits) + 1)[:, None]
                ap = []
                for i in range(10):
                    envelope = np.maximum.accumulate(np.r_[1, precision[:, i], 0][::-1])[::-1]
                    values = np.interp(grid, np.r_[0, recall[:, i], 1], envelope)
                    ap.append(np.mean((values[:-1] + values[1:]) / 2))
                results.append(ap)
            scores = np.array(results)
            actual = [scores[:, 0].mean(), scores.mean()]
            if not np.allclose(actual, [float(row["mAP50"]), float(row["mAP50_95"])],
                               atol=1e-4, rtol=0):
                raise ValueError(f"Unexpected AP in {view}")
            print(f"{view}: {len(expected)} images, mAP50 {actual[0]:.6f}, mAP50_95 {actual[1]:.6f}")


def main(files):
    known = json.loads((DATA / "release_assets.json").read_text(encoding="utf-8"))
    for path in files:
        if path.name not in known:
            raise ValueError(f"Unknown release file {path.name}")
        with path.open("rb") as stream:
            if digest(stream) != known[path.name]["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {path.name}")
        with zipfile.ZipFile(path) as archive:
            if path.name.endswith("checkpoints.zip"):
                verify_checkpoints(archive, known[path.name]["release"])
            elif path.name.endswith("paired-stats.zip"):
                verify_a60(archive)
            elif archive.testzip() is not None:
                raise ValueError(f"Corrupt capture in {path.name}")
        print(f"Verified {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="One or more original release ZIP files")
    main(parser.parse_args().files)
