#!/usr/bin/env python3
"""Precompute per-teacher scale-align MOMENTS (masked mean/std of ΔΔG over train cells) for
train.teacher_mixture. Writes teacher_align_moments.json keyed by cache-dir name so the 5 CV-fold
array runs READ it (no per-run recompute / json race). FoldX (graphs_reg) is the alignment reference.

Teachers: foldx (graphs_reg), baddg (graphs_baddg), prompt (graphs_promptddg), p1pred per fold
(graphs_p1pred_f0..f4). Same masked-moment definition as build_teacher_consensus.compute_moments.

  srun -p cpu -c 8 --mem=32G -t 40 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_teacher_align_moments.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def main() -> int:
    excl = set(getattr(C, "EXCLUDE_CIDS", []) or [])
    cids = [p.stem for p in sorted(C.REG_GRAPH_CACHE.glob("*.pt")) if p.stem not in excl]
    dirs = [C.REG_GRAPH_CACHE, C.BADDG_GRAPH_CACHE, C.PROMPTDDG_GRAPH_CACHE] \
        + [C.p1pred_self_cache(f) for f in range(5)]
    out_path = C.CACHE_DIR / "teacher_align_moments.json"
    momn = json.loads(out_path.read_text()) if out_path.exists() else {}
    print(f"[moments] {len(cids)} FoldX cids; {len(dirs)} teacher dirs -> {out_path}", flush=True)
    for cd in dirs:
        key = cd.name
        if key in momn:
            print(f"[moments] {key}: cached {momn[key]}", flush=True)
            continue
        s = ss = n = 0.0
        for cid in cids:
            p = cd / f"{cid}.pt"
            if not p.exists():
                continue
            g = torch.load(p, map_location="cpu", weights_only=False)
            v = g["y"].float()[g["mask"] > 0]
            s += float(v.sum()); ss += float((v * v).sum()); n += v.numel()
        mu = s / max(n, 1.0)
        sd = float(max(ss / max(n, 1.0) - mu * mu, 1e-12) ** 0.5)
        momn[key] = [mu, sd]
        print(f"[moments] {key}: n={int(n)} mu={mu:.4f} sd={sd:.4f}", flush=True)
        out_path.write_text(json.dumps(momn, indent=2))    # write incrementally
    print("[moments] done:", json.dumps(momn, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
