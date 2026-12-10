#!/usr/bin/env python3
"""Training-only X-ray photometric transforms used by the paper.

The input is an Ultralytics labels dictionary containing a BGR uint8 image.
Enabled transforms are inserted before Format, after the standard transforms.
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image

INJECTED: list = []


class ChannelGain:
    """Random per-channel gain (white-balance jitter). Green moves half as much."""

    def __init__(self, p: float = 0.5, gain: float = 0.12, seed: int | None = None):
        self.p = float(p)
        self.gain = float(gain)
        self.rng = random.Random(seed) if seed is not None else random
        self.calls = 0
        self.fired = 0

    def sample_gains(self) -> np.ndarray:
        d = np.array([self.rng.uniform(-self.gain, self.gain) for _ in range(3)], dtype=np.float32)
        g = np.ones(3, dtype=np.float32)
        g[0] = 1.0 + d[0]          # B
        g[2] = 1.0 + d[2]          # R
        g[1] = 1.0 + 0.5 * d[1]    # G
        return g

    def __call__(self, labels: dict) -> dict:
        if self.p <= 0 or labels is None:
            return labels
        self.calls += 1
        if self.rng.random() > self.p:
            return labels
        self.fired += 1
        img = labels.get("img")
        if img is None:
            return labels
        labels["img"] = np.clip(img.astype(np.float32) * self.sample_gains(), 0, 255).astype(img.dtype)
        return labels


class LowDoseNoise:
    """Poisson noise emulating a lower-dose detector (fewer photons).

    Matches the `noise_poisson_*` family used by robustness_probe.py, so training
    augmentation and evaluation degradation share one definition.
    """

    def __init__(self, p: float = 0.3, gain_min: float = 0.5, seed: int | None = None):
        self.p = float(p)
        self.gain_min = float(gain_min)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.calls = 0
        self.fired = 0

    def __call__(self, labels: dict) -> dict:
        if self.p <= 0 or labels is None:
            return labels
        self.calls += 1
        if self.rng.random() > self.p:
            return labels
        img = labels.get("img")
        if img is None:
            return labels
        self.fired += 1
        g = float(self.rng.uniform(self.gain_min, 1.0))
        x = np.maximum(img.astype(np.float32) * g, 0)
        out = self.np_rng.poisson(x).astype(np.float32) / g
        labels["img"] = np.clip(out, 0, 255).astype(img.dtype)
        return labels


class AdditiveHue:
    """Uniform circular hue rotation, sampled per image from [-deg, +deg].

    Why this exists next to hsv_h
    -----------------------------
    ultralytics applies `h_new = (h * r) % 180` with r in [1-hsv_h, 1+hsv_h], i.e.
    a *multiplicative* gain. The displacement therefore scales with each pixel's own
    hue and vanishes as hue approaches 0. At hsv_h=0.05 the orange background peak
    (hue ~17 in OpenCV units) moves by only +-1.7 deg, while the blue knife
    (~110 units) moves by +-10.6 deg. No value of hsv_h can push the dominant orange
    band past a few degrees, so hsv_h can never "cover" a real device shift of +-20 deg.

    AdditiveHue is the explicit coverage operator: every pixel rotates by the same
    angle, so raising `deg` genuinely widens the set of colour mappings seen.
    """

    def __init__(self, p: float = 0.5, deg: float = 20.0, seed: int | None = None):
        self.p = float(p)
        self.deg = float(deg)
        self.rng = random.Random(seed) if seed is not None else random
        self.calls = 0
        self.fired = 0

    def __call__(self, labels: dict) -> dict:
        if self.p <= 0 or labels is None:
            return labels
        self.calls += 1
        if self.rng.random() > self.p:
            return labels
        img = labels.get("img")
        if img is None:
            return labels
        self.fired += 1
        d = self.rng.uniform(-self.deg, self.deg)
        rgb = img[..., ::-1]
        hsv = np.asarray(Image.fromarray(rgb).convert("HSV"), dtype=np.int16)
        hsv[..., 0] = (hsv[..., 0] + int(round(d / 360.0 * 256))) % 256
        out = np.asarray(Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB"), dtype=np.uint8)
        labels["img"] = out[..., ::-1].copy()
        return labels


def inject_robust_aug(dataset, gain_p: float = 0.0, gain_range: float = 0.12,
                      noise_p: float = 0.0, noise_gain_min: float = 0.5,
                      hue_add_p: float = 0.0, hue_add_deg: float = 20.0,
                      seed: int = 0) -> dict:
    """Insert the enabled transforms just before `Format`.

    Raises nothing on failure by itself -- the caller must check info["injected"].
    A silent no-op is the failure mode we care about: it would produce a training
    run with a different recipe than the one we report.
    """
    info = {"requested": {"gain_p": gain_p, "gain_range": gain_range,
                          "noise_p": noise_p, "noise_gain_min": noise_gain_min,
                          "hue_add_p": hue_add_p, "hue_add_deg": hue_add_deg},
            "injected": False, "added": []}
    compose = getattr(dataset, "transforms", None)
    chain = getattr(compose, "transforms", None)
    if chain is None:
        info["error"] = "dataset.transforms has no .transforms list"
        return info
    names = [type(t).__name__ for t in chain]
    idx = next((i for i, n in enumerate(names) if n == "Format"), None)
    if idx is None:
        info["error"] = "no Format step found; chain=" + str(names)
        return info

    to_add = []
    if gain_p > 0:
        to_add.append(ChannelGain(p=gain_p, gain=gain_range, seed=seed))
    if noise_p > 0:
        to_add.append(LowDoseNoise(p=noise_p, gain_min=noise_gain_min, seed=seed + 1))
    if hue_add_p > 0:
        to_add.append(AdditiveHue(p=hue_add_p, deg=hue_add_deg, seed=seed + 2))
    if not to_add:
        info["error"] = "nothing enabled (both p are 0)"
        return info

    for k, aug in enumerate(to_add):
        chain.insert(idx + k, aug)
        INJECTED.append(aug)
        info["added"].append(type(aug).__name__)
    info.update({"injected": True, "index": idx,
                 "chain_before": names, "chain_after": [type(t).__name__ for t in chain]})
    return info


def inject_channel_gain(dataset, p: float, gain: float, seed: int | None = None) -> dict:
    """Back-compat shim for the earlier gain-only arm."""
    return inject_robust_aug(dataset, gain_p=p, gain_range=gain, seed=seed or 0)
