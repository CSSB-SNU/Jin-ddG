#!/usr/bin/env python3
"""Find the real source of NaN: scan every cached graph's tensors for non-finite
values / out-of-range edges, and forward an UNTRAINED model over every graph to
see which inputs produce non-finite logits. CPU-only (fast, no CUDA init)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from dataset import collate
from egnn import EGNN


def scan_inputs():
    bad = []
    for p in sorted(C.GRAPH_CACHE.glob("*.pt")):
        d = torch.load(p, weights_only=False)
        n = int(d["num_nodes"])
        iss = []
        if n == 0:
            iss.append("num_nodes=0")
        if not torch.isfinite(d["pos"]).all():
            iss.append("pos_nonfinite")
        if d["pos"].abs().max() > 1e4 if d["pos"].numel() else False:
            iss.append(f"pos_huge({d['pos'].abs().max():.1e})")
        ea = d["edge_attr"]
        if ea.numel() and not torch.isfinite(ea).all():
            iss.append("edge_attr_nonfinite")
        ei = d["edge_index"]
        if ei.numel() and (int(ei.max()) >= n or int(ei.min()) < 0):
            iss.append(f"edge_idx_oob(max={int(ei.max())},n={n})")
        if (d["aa_idx"] < 0).any() or (d["aa_idx"] >= C.N_AA).any():
            iss.append("aa_idx_oob")
        if (d["side"] < 0).any() or (d["side"] > 1).any():
            iss.append("side_oob")
        if iss:
            bad.append((p.stem, n, iss))
    return bad


def forward_scan(cids):
    """Forward an untrained model over the given cids; report non-finite logits."""
    torch.manual_seed(0)
    model = EGNN().eval()
    bad = []
    for cid in cids:
        p = C.GRAPH_CACHE / f"{cid}.pt"
        if not p.exists():
            continue
        d = torch.load(p, weights_only=False)
        if int(d["num_nodes"]) == 0:
            continue
        b = collate([d])
        with torch.no_grad():
            logits = model(b)
        if not torch.isfinite(logits).all():
            nb = int((~torch.isfinite(logits)).any(dim=1).sum())
            bad.append((cid, int(d["num_nodes"]), nb,
                        bool(torch.isfinite(d["pos"]).all()),
                        int(d["edge_index"].shape[1])))
    return bad


def main() -> int:
    print("=== 1) input tensor scan (all cached graphs) ===", flush=True)
    bad = scan_inputs()
    print(f"graphs with bad inputs: {len(bad)}")
    for b in bad[:40]:
        print("   ", b)

    print("\n=== 2) untrained-model forward scan ===", flush=True)
    fbad = forward_scan()
    print(f"graphs producing non-finite logits (untrained model): {len(fbad)}")
    print("   cid | n_nodes | n_bad_nodes | pos_finite | n_edges")
    for b in fbad[:40]:
        print("   ", b)

    # are the failing graphs the DMS/built ones?
    if C.SPLIT_JSON.exists():
        split = json.loads(C.SPLIT_JSON.read_text())
        valset = set(split.get("val", []))
        fset = {b[0] for b in fbad}
        print(f"\nfailing graphs in DMS val set: {sorted(fset & valset)}")
        built = {c for c in C.DMS_CID_OVERRIDE.values()}
        print(f"failing graphs among locally-built: {sorted(fset & built)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
