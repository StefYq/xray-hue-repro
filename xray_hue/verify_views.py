"""Check locally prepared PNGs against the archived file digests without modifying them."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import struct
import zlib

ROOT = Path(__file__).resolve().parents[1]


def reencoded_hashes(raw):
    """Try the experiment runner's two lossless zlib packings of the same scanlines."""
    if not raw.startswith(b"\x89PNG\r\n\x1a\n") or raw[12:16] != b"IHDR":
        raise ValueError("Expected a PNG file")
    pos = 8
    chunks = []
    while pos < len(raw):
        size, kind = struct.unpack_from(">I4s", raw, pos)
        end = pos + 8 + size
        if end + 4 > len(raw) or zlib.crc32(raw[pos+4:end]) != int.from_bytes(raw[end:end+4], "big"):
            raise ValueError("Invalid PNG chunk")
        if kind == b"IDAT":
            chunks.append(raw[pos+8:end])
        elif kind not in (b"IHDR", b"IEND"):
            return
        pos = end + 4
    stream = zlib.decompressobj()
    scanlines = stream.decompress(b"".join(chunks), 128 * 1024 * 1024)
    if not stream.eof or stream.unused_data:
        raise ValueError("Invalid or oversized PNG data")
    for strategy in (zlib.Z_FILTERED, zlib.Z_DEFAULT_STRATEGY):
        encoder = zlib.compressobj(1, zlib.DEFLATED, 15, 9, strategy)
        compressed = encoder.compress(scanlines) + encoder.flush()
        digest = sha256(raw[:33])
        for start in range(0, len(compressed), 65536):
            block = b"IDAT" + compressed[start:start+65536]
            digest.update(struct.pack(">I", len(block)-4))
            digest.update(block)
            digest.update(struct.pack(">I", zlib.crc32(block)))
        digest.update(raw[-12:])
        yield digest.hexdigest()


def verify(item):
    path, expected = item
    raw = path.read_bytes()
    if sha256(raw).hexdigest() == expected:
        return "exact"
    if expected in reencoded_hashes(raw):
        return "repacked"
    raise ValueError(f"No archived PNG encoding matched {path}")


def check_views(source, dataset, views=None, workers=4):
    with (ROOT / "data/view_hashes.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    available = {r["view"] for r in rows}
    selected = set(views or available)
    if not selected or not selected <= available:
        raise ValueError(f"Choose views from {sorted(available)}")
    for view in sorted(selected):
        expected = {r["stem"]: r["sha256"] for r in rows if r["view"] == view}
        folder = source / "images" / view
        if set(expected) != {p.stem for p in folder.glob("*.png")}:
            raise ValueError(f"Missing or unexpected PNGs in {folder}")
        tasks = [(folder / (stem + ".png"), digest) for stem, digest in expected.items()]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            counts = Counter(pool.map(verify, tasks))
        print(f"{view}: {counts['exact']} exact, {counts['repacked']} repacked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset", choices=("opixray", "pdsxray"), required=True)
    parser.add_argument("--views", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check_views(args.source, args.dataset, args.views, args.workers)
