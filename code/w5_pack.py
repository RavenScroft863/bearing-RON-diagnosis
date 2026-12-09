#!/usr/bin/env python3
"""Pack per-file npz (from w5_pb_feats.py) into a single memmap-friendly npz.

Avoids holding everything in RAM: writes X as a raw .npy memmap, F and meta
as arrays, then reports sizes.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

EXPORT = Path("/data/cache/export_w5")
OUT = Path("/data/cache/pb_feats_w5.npz")


def main():
    files = sorted(EXPORT.glob("*.npz"))
    print(f"{len(files)} files", flush=True)
    tot = 0
    shapes = set()
    for f in files:
        z = np.load(f, allow_pickle=True)
        shapes.add(z["im"].shape[1:])
        tot += z["im"].shape[0]
        z.close()
    assert len(shapes) == 1, shapes
    shape = shapes.pop()
    print(f"total windows {tot} shape {shape}", flush=True)

    X = np.lib.format.open_memmap("/data/cache/X_w5.npy", mode="w+",
                                  dtype=np.float32, shape=(tot, *shape))
    F = np.zeros((tot, 5), np.float32)
    meta = []
    i = 0
    for k, f in enumerate(files):
        z = np.load(f, allow_pickle=True)
        im, ph = z["im"], z["ph"]
        n = im.shape[0]
        X[i:i + n] = im
        F[i:i + n] = ph
        info = z["info"].item()
        meta += [info] * n
        i += n
        z.close()
        if k % 200 == 0:
            print(f"  {k}/{len(files)} rows={i}", flush=True)
    X.flush()
    np.save("/data/cache/F_w5.npy", F)
    np.save("/data/cache/meta_w5.npy", np.array(meta, dtype=object))
    print(f"done rows={i}")


if __name__ == "__main__":
    main()
