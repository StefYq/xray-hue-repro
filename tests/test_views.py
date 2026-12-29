"""Check manifest boundaries and lossless PNG hash verification."""
import struct
from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import zlib

from xray_hue.followup import read
from xray_hue.verify_views import ROOT, verify


def png(level):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    data = zlib.compress(b"\0\x10\x20\x30", level)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b"")


class Views(unittest.TestCase):
    def test_read_only_verification(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "view.png"
            path.write_bytes(png(9))
            self.assertEqual(verify((path, sha256(png(9)).hexdigest())), "exact")
            self.assertEqual(verify((path, sha256(png(1)).hexdigest())), "repacked")
            with self.assertRaises(ValueError):
                verify((path, "0" * 64))
            self.assertEqual(path.read_bytes(), png(9))

    def test_target_sets(self):
        records = read(ROOT / "data/pdsxray_target_files.csv")
        unmatched = {r["stem"] for r in read(ROOT / "data/domain2_unmatched.csv")}
        pairs = read(ROOT / "data/pdsxray_target_pairs.csv")
        self.assertEqual(len(unmatched), 681)
        for domain, expected in (("domain2", 3657), ("domain3", 5027)):
            stems = {r["stem"] for r in pairs if r["domain_pair"] == domain + "|" + domain + "_pds"}
            self.assertEqual(len(stems), expected)
            for split in (domain, domain + "_pds"):
                self.assertEqual(stems, {Path(r["image"]).stem for r in records if r["set"] == split})
            if domain == "domain2":
                self.assertTrue(stems.isdisjoint(unmatched))

    def test_source_overlap(self):
        rows = read(ROOT / "data/pdsxray_source_split.csv")
        train = {r["image_sha256"] for r in rows if r["set"] == "train"}
        for split, n in (("val", 483), ("domain1_test", 720)):
            self.assertEqual(sum(r["set"] == split and r["image_sha256"] not in train for r in rows), n)


if __name__ == "__main__":
    unittest.main()
