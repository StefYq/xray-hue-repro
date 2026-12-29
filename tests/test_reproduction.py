"""Regression checks that run without datasets, checkpoints or third-party packages."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from xray_hue.analysis import load_grid, domain1, MODELS, VIEWS
from xray_hue.followup import SEEDS, choose, read, RULE
from xray_hue.reproduce import ROOT, main
from xray_hue.run import train_args, val_args


class PaperResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.out = Path(cls.temp.name) / "results with spaces"
        with redirect_stdout(StringIO()):
            main(cls.out)

    def rows(self, name, **filters):
        return [r for r in read(self.out / (name + ".csv"))
                if all(r[k] == str(v) for k, v in filters.items())]

    def row(self, name, **filters):
        rows = self.rows(name, **filters)
        self.assertEqual(len(rows), 1, (name, filters))
        return rows[0]

    def test_coverage(self):
        for dataset, expected in (("opixray", [78.75, 64.65, 0.85, 90.20]),
                                  ("pdsxray", [75.43, 28.47, 2.69, 62.93])):
            rows = self.rows("hue_coverage", dataset=dataset, band="all")
            rows.append(self.row("hue_coverage", dataset=dataset, band="orange", alpha=.05))
            self.assertEqual([round(float(r["F2_pct"]), 2) for r in rows], expected)

    def test_seedwise_minima_and_curves(self):
        self.assertEqual(len(self.rows("table_S3_opixray_11_angles")), 55)
        self.assertEqual(len(self.rows("opixray_cross_detector")), 99)
        for arm, value in (("Base", 8.60), ("C3", 51.39), ("C4", 86.35), ("BaseHue40", 82.51)):
            row = self.row("opixray_worst_side", arm=arm)
            self.assertAlmostEqual(float(row["worst_side_pct_mean"]), value, places=2)
        one_side = self.row("table_S3_opixray_11_angles", arm="C4", angle_deg=-50)
        self.assertAlmostEqual(float(one_side["mAP50_pct_mean"]), 86.59, places=2)
        for m, value in (("mAP50", 3.84), ("mAP50_95", 2.16)):
            row = self.row("opixray_basehue40", angle_or_lower="lower", metric=m)
            self.assertAlmostEqual(float(row["C4_vs_BaseHue40_pp_mean"]), value, places=2)

    def test_ablation(self):
        self.assertEqual(len(self.rows("opixray_ablation")), 72)
        for view, ref, expected in (("gain", "C4NoGain", 23.78), ("noise", "C4NoNoise", 1.97)):
            row = self.row("opixray_ablation_effects", arm="C4", reference=ref, view=view, metric="mAP50")
            self.assertAlmostEqual(float(row["difference_pp_mean"]), expected, places=2)

    def test_validation_rule_and_sensitivity(self):
        self.assertEqual(len(self.rows("pds_selection_sensitivity")), 448)
        for sample in ("full", "excluded"):
            for eps, tau, expected in ((2., .5, [60]*4), (.75, .5, [40]*4), (2., 1.25, [40, 40, 60, 40])):
                choices = self.rows("pds_selection_sensitivity", sample=sample, epsilon_pp=eps, tau_pp=tau)
                self.assertEqual([int(x["selected_R"]) for x in choices], expected)
        self.assertEqual([int(r["selected_R"]) for r in self.rows("pds_epsilon", epsilon_pp=1.)],
                         [60, 40, 60, 40])
        candidates = [dict(R=60, W_pct=67., drop_pp=.75), dict(R=40, W_pct=66.5, drop_pp=.5)]
        self.assertEqual(choose(candidates, .75, .5), 40)
        self.assertEqual(choose(candidates, .75, 0), 60)

    def test_test_scores_and_base_cannot_select_range(self):
        grid = {(a, s, split, v): dict(mAP50=50., mAP50_95=30.)
                for a in MODELS for s in SEEDS for split in ("val", "test") for v in VIEWS}
        before = domain1(grid, "full", RULE)[2]
        for (arm, _, split, _), scores in grid.items():
            if split == "test" or arm == "Base":
                scores["mAP50"] = 99. if arm != "C3" else 0.
            scores["mAP50_95"] = 0. if arm == "C3" else 90.
        self.assertEqual(before, domain1(grid, "full", RULE)[2])

    def test_domain1_and_target_contrasts(self):
        row = self.row("pds_domain1_contrasts", sample="full", split="test",
                       metric="mAP50", arm="A60", reference="C4")
        self.assertAlmostEqual(float(row["clean_pp_mean"]), -1.20, places=2)
        self.assertAlmostEqual(float(row["minimum_pp_mean"]), .82, places=2)
        for ref, expected in (("Base", (14.05, 6.12)), ("C4", (2.15, -.52))):
            for d, value in zip((2, 3), expected):
                row = self.row("pds_target_contrasts", arm="A60", reference=ref,
                               domain=f"domain{d}", metric="mAP50")
                self.assertAlmostEqual(float(row["B_pp_mean"]), value, places=2)

    def test_paired_intervals(self):
        self.assertEqual(len(self.rows("a60pds_s100_intervals")), 20)
        for d, expected in ((2, [13.83, 12.89, 14.85]), (3, [7.85, 7.02, 8.75])):
            row = self.row("a60pds_s100_intervals", domain=d, training_seed=100,
                           reference="basepds", metric="mAP50")
            self.assertEqual([round(float(row[k]), 2) for k in
                              ("estimate_pp", "lower95_pp", "upper95_pp")], expected)

    def test_do_not_overwrite_archived_inputs(self):
        with self.assertRaises(ValueError):
            main(ROOT / "results")


class Protocol(unittest.TestCase):
    def test_reject_corrupt_grid(self):
        row = read(ROOT / "results/opixray_ablation.csv")[0]
        expected = {(row["arm"], int(row["seed"]), "test", "clean"): 1776}
        for bad in ([], [row, row], [dict(row, mAP50="nan")], [dict(row, images="1775")]):
            with self.assertRaises(ValueError):
                load_grid(bad, expected)

    def test_training_and_validation(self):
        a = SimpleNamespace(data=Path("sample.yaml"), out=Path("run"), device="0", detector="YOLO11n",
                            dataset="opixray", split="val", seed=100)
        for seed in SEEDS:
            a.seed = seed
            for arm in ("C3NoGain", "C3NoNoise", "C4NoGain", "C4NoNoise"):
                a.arm = arm
                self.assertEqual(train_args(a)["hsv_h"], .05)
        a.arm = "A60"
        with self.assertRaises(ValueError):
            train_args(a)
        a.dataset = "pdsxray"
        for arm in MODELS:
            a.arm = arm
            self.assertEqual(train_args(a)["epochs"], 150)
        self.assertEqual(val_args(a)["batch"], 32)
        a.detector = "RT-DETR-L"
        with self.assertRaises(ValueError):
            val_args(a)
        a.dataset = "opixray"
        options = val_args(a)
        self.assertEqual((options["rect"], options["batch"], options["max_det"]), (False, 16, 300))


if __name__ == "__main__":
    unittest.main()
