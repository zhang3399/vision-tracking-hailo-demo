#!/usr/bin/env python3
"""
把 ./calib_npy/*.npy 汇总成一个 DFC 需要的标定文件 calib_set.npy，形状 (N, 640, 640, 3) float32。

DFC 3.30 的 --calib-set-path 官方约定就是"一个 .npy 文件"，内容 (calib_size, h, w, c)。
705 张 × 4.9 MB ≈ 3.4 GB，7.7 GB 内存的机器上优化阶段容易吃满，所以默认取 256 张：
先取每张原图的版本（不带 _aug），再用增强图均匀补齐。
"""
import glob
import os

import numpy as np

NPY_DIR = "/home/zhang3304/calib_npy"
OUT = "/home/zhang3304/calib_set.npy"
N = int(os.environ.get("NUM_SAMPLES", "256"))

files = sorted(glob.glob(os.path.join(NPY_DIR, "*.npy")))
if not files:
    raise SystemExit(f"{NPY_DIR} 里没有 .npy，请先跑 make_calib_npy.py")

orig = [f for f in files if "_aug" not in os.path.basename(f)]
aug = [f for f in files if "_aug" in os.path.basename(f)]

# 原图全要，不够再用增强图均匀补齐
picked = orig[:]
if len(picked) < N and aug:
    need = N - len(picked)
    idx = np.linspace(0, len(aug) - 1, need).round().astype(int)
    picked += [aug[i] for i in sorted(set(idx.tolist()))]
picked = picked[:N]

arr = np.empty((len(picked), 640, 640, 3), dtype=np.float32)
for i, f in enumerate(picked):
    a = np.load(f)
    if a.shape != (640, 640, 3):
        raise SystemExit(f"形状不对: {f} {a.shape}")
    arr[i] = a

np.save(OUT, arr)
print(f"标定集: {len(picked)} 张 (原图 {len(orig)}, 增强图 {len(aug)} 可选)")
print(f"输出  : {OUT}  shape={arr.shape} dtype={arr.dtype} "
      f"range=[{arr.min():.4f},{arr.max():.4f}]  {arr.nbytes/1e9:.2f} GB")
