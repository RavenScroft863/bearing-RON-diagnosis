#!/usr/bin/env python3
"""Paderborn (PU) .mat loader -- verified KAt layout.

Record name code:  N<speed>_M<load>_F<force>_<bearing>_<rep>.mat
  e.g. N15_M07_F10_KA04_1  -> 1500 rpm, 0.7 Nm, 1000 N, bearing KA04, rep 1
Signals inside: vibration_1 (64 kHz), phase_current_1/2 (64 kHz),
speed / torque / force (4 kHz), bearing temp (1 Hz).
"""
import os
import re

import numpy as np
import scipy.io as sio

import os as _os
PB = _os.environ.get("PB_DIR", "/home/admin/datasets/paderborn")
CODE = re.compile(r"N(\d+)_M(\d+)_F(\d+)_([A-Za-z]+[\d]*)_(\d+)\Z")


def load(f):
    m = sio.loadmat(f)
    k = [x for x in m if not x.startswith("__")][0]
    mm = m[k][0, 0]
    rec = {}
    # 关键：X 通道是空的, Y 通道带名字（force/speed/torque/vibration_1/...）
    for fld in ("Y", "X"):
        arr = mm[fld]
        for i in range(arr.shape[1]):
            g = arr[0, i]
            name = str(np.ravel(g["Name"])[0]) if g["Name"].size else ""
            ras = str(np.ravel(g["Raster"])[0]) if g["Raster"].size else ""
            d = np.ravel(g["Data"]).astype(float)
            if name == "vibration_1":
                rec["vib"] = d
            elif name.startswith("phase_current"):
                rec.setdefault("cur", []).append(d)
            elif name in ("speed", "torque", "force"):
                rec[name] = d
            elif ras == "Temp_1Hz" and name:
                rec[name] = d
    code = os.path.basename(f).rsplit(".", 1)[0]
    mt = CODE.search(code)
    rec.update(code=code, brg=mt.group(4), speed_code=int(mt.group(1)),
               load_code=int(mt.group(2)), force_code=int(mt.group(3)),
               rep=int(mt.group(5)), path=f)
    return rec


def rpm(rec):
    s = rec.get("speed")
    return float(np.median(s)) if s is not None and len(s) else float("nan")


if __name__ == "__main__":
    import glob
    fs = sorted(glob.glob(PB + "/*/*.mat"))
    print("files", len(fs))
    for f in (fs[0], fs[len(fs) // 2], fs[-1]):
        r = load(f)
        print(r["code"], r["brg"], r["speed_code"], r["load_code"], r["force_code"],
              "vib", len(r["vib"]), "cur", [len(c) for c in r.get("cur", [])],
              "rpm", round(rpm(r), 1), "torque", len(r.get("torque", [])))
