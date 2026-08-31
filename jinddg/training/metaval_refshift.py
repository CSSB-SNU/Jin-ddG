"""Per-step reference-shift augmentation of the DMS meta-validation labels for L2RW.

Selection rule (fixed per complex): per CDR pick <=cap residues with the widest mutant-ddG
spread, among the >=4.5A max-independent-set nodes that have >=1 band candidate. A residue's
new "WT" is drawn each step from { measured non-WT mutant : mult*KD_wt < KD < kd_max } with
P proportional to exp(BLOSUM62(WT, mut)); every mutation at that residue is shifted by -ddG(ref).
The original WT enters as a mutation at -ddG(ref); the chosen ref becomes the new WT (dropped).

build_shift_spec() precomputes the per-node candidate sets (fold-independent, from the cached
tmp/refshift/data.json analysis intermediate). RefShiftSampler maps the spec onto a collated
meta-val batch and, each step, returns freshly shifted (y, mask, aa_idx) tensors -- the node's
native-residue input feature (aa_idx) is re-referenced to the drawn ref so the model SEES the new
WT (input + label both move); the rest of the graph inputs (coords/edges) are untouched.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from jinddg import config as C

_DATA_JSON = C.HERE / "tmp" / "refshift" / "data.json"


def _blosum():
    from Bio.Align import substitution_matrices
    return substitution_matrices.load("BLOSUM62")


def blosum62_matrix() -> np.ndarray:
    """BLOSUM62 as a [20,20] float array indexed by C.AA_ORDER (row=WT, col=candidate)."""
    BL = _blosum()
    M = np.zeros((20, 20), dtype=np.float32)
    for i, a in enumerate(C.AA_ORDER):
        for j, b in enumerate(C.AA_ORDER):
            try:
                M[i, j] = float(BL[a, b])
            except Exception:
                M[i, j] = float(BL[b, a])
    return M


def build_shift_spec(mult: float = 5.0, cap: int = 2, kd_max: float = 1000.0,
                     data_json: Path = _DATA_JSON) -> dict:
    """Per-complex selection + band candidates + BLOSUM log-weights. Reuses the cached
    analysis intermediate (nodes with mutants{mt:[kd,ddg]}, wt_aa/wt_kd_nM/cdr/node_idx;
    feas[(cid,cdr)].mis_keys = the >=4.5A max-independent set)."""
    D = json.loads(Path(data_json).read_text())
    nodes, feas = D["nodes"], D["feas"]
    BL = _blosum()

    def blo(a: str, b: str) -> float:
        for k in ((a, b), (b, a)):
            try:
                return float(BL[k])
            except Exception:
                continue
        return -4.0

    spec_nodes = []
    for fk, fv in feas.items():
        cid, cdr = fk.split("|")
        elig = []
        for nk in fv["mis_keys"]:
            rec = nodes[nk]
            wt, wtkd = rec["wt_aa"], rec.get("wt_kd_nM")
            if wtkd is None:
                continue
            muts = rec["mutants"]                       # {mt: [kd, ddg]}
            ddgs = [v[1] for v in muts.values()]
            cands = []
            for mt, (kd, ddg) in muts.items():
                if kd is None or mt == wt:
                    continue
                if mult * wtkd < kd < kd_max:
                    aa = C.AA_TO_IDX.get(mt)
                    if aa is not None:
                        cands.append((int(aa), float(ddg), blo(wt, mt)))
            if not cands:
                continue
            spread = (max(ddgs) - min(ddgs)) if len(ddgs) > 1 else 0.0
            elig.append((spread, rec, cands))
        elig.sort(key=lambda x: -x[0])
        for spread, rec, cands in elig[:cap]:
            wt_aa_idx = C.AA_TO_IDX.get(rec["wt_aa"])
            if wt_aa_idx is None:
                continue
            spec_nodes.append(dict(
                cid=rec["cid"], node_idx=int(rec["node_idx"]), wt_aa_idx=int(wt_aa_idx),
                cdr=cdr, spread=float(spread),
                candidates=[dict(aa_idx=a, g=g, logw=w) for (a, g, w) in cands]))
    return dict(mult=mult, cap=cap, kd_max=kd_max, n_nodes=len(spec_nodes), nodes=spec_nodes)


def load_or_build_spec(path: str = "", mult: float = 5.0, cap: int = 2,
                       kd_max: float = 1000.0) -> dict:
    """Load the spec JSON at `path` if given/exists, else build it (and write to the default
    cache path when `path` is empty)."""
    if path and Path(path).exists():
        return json.loads(Path(path).read_text())
    spec = build_shift_spec(mult=mult, cap=cap, kd_max=kd_max)
    out = Path(path) if path else (C.CACHE_DIR / f"metaval_shift_spec_m{mult}_cap{cap}.json")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(spec))
    except Exception:
        pass
    return spec


class RefShiftSampler:
    """Maps a shift spec onto a collated meta-val batch; `apply(rng)` returns freshly
    reference-shifted (y, mask) GPU tensors. Non-selected residues keep their original ddG."""

    def __init__(self, vb: dict, full_mask: torch.Tensor, spec: dict, device, temp: float = 1.0):
        self.device = device
        self.temp = float(temp)             # P(ref) prop. exp(BLOSUM / temp)
        self.y0 = vb["y"].detach().clone().float()
        self.m0 = full_mask.detach().clone().float()
        # WT native-residue node feature (model.py: aa_embed(batch["aa_idx"])); consistent
        # re-referencing changes this to the ref AA so the model SEES the new WT (input+label).
        self.aa_idx0 = vb["aa_idx"].detach().clone()
        N, T = self.y0.shape

        batch = vb["batch"]
        cids = list(vb["cids"])
        counts = torch.bincount(batch, minlength=len(cids))
        offsets = (torch.cumsum(counts, 0) - counts).tolist()   # start row per graph
        cid2off = {cids[gi]: int(offsets[gi]) for gi in range(len(cids))}

        rows, wtcol, cand_aa, cand_g, cand_logw = [], [], [], [], []
        n_skipped = 0
        for nd in spec["nodes"]:
            off = cid2off.get(nd["cid"])
            if off is None:                                     # cid not in this fold's meta-val
                continue
            row = off + int(nd["node_idx"])
            if not (0 <= row < N) or float(self.m0[row].sum()) == 0.0:
                n_skipped += 1
                continue
            cs = nd["candidates"]
            rows.append(row); wtcol.append(int(nd["wt_aa_idx"]))
            cand_aa.append([c["aa_idx"] for c in cs])
            cand_g.append([float(c["g"]) for c in cs])
            cand_logw.append([float(c["logw"]) for c in cs])
        self.K = len(rows)
        self.n_skipped = n_skipped
        if self.K == 0:
            return
        Cmax = max(len(c) for c in cand_aa)
        aa = torch.zeros((self.K, Cmax), dtype=torch.long)
        g = torch.zeros((self.K, Cmax), dtype=torch.float32)
        lw = torch.full((self.K, Cmax), -1e9, dtype=torch.float32)
        for i in range(self.K):
            n = len(cand_aa[i])
            aa[i, :n] = torch.tensor(cand_aa[i], dtype=torch.long)
            g[i, :n] = torch.tensor(cand_g[i], dtype=torch.float32)
            lw[i, :n] = torch.tensor(cand_logw[i], dtype=torch.float32)
        self.rows = torch.tensor(rows, dtype=torch.long, device=device)
        self.wtcol = torch.tensor(wtcol, dtype=torch.long, device=device)
        self.cand_aa = aa.to(device)
        self.cand_g = g.to(device)
        self.cand_logw = (lw / max(self.temp, 1e-9)).to(device)   # temperature-scaled logits
        self.ar = torch.arange(self.K, device=device)

    def apply(self, rng: np.random.Generator):
        """Return (y, mask, aa_idx): for each selected residue a fresh BLOSUM-weighted band ref
        is drawn -- its native-residue feature (aa_idx) becomes the ref, its ddGs shift by -g,
        the ref column is dropped (new WT self) and the original WT enters as a mutation at -g.
        All non-selected rows == the pristine (y0, m0, aa_idx0). `rng` = numpy Generator (per-step)."""
        if self.K == 0:
            return self.y0, self.m0, self.aa_idx0
        # Gumbel-max categorical over candidate log-weights (== softmax(logw) sampling).
        u = torch.from_numpy(rng.random((self.K, self.cand_logw.shape[1])).astype("float32")).to(self.device)
        u = u.clamp_(1e-9, 1.0 - 1e-9)
        gum = -torch.log(-torch.log(u))
        j = (self.cand_logw + gum).argmax(dim=1)              # [K] chosen candidate per node
        aa_r = self.cand_aa[self.ar, j]                        # [K] new-WT (ref) column
        g = self.cand_g[self.ar, j]                            # [K] ref ddG
        # bulk shift: subtract g from every measured cell of selected rows (vectorized).
        G = torch.zeros(self.y0.shape[0], device=self.device)
        G[self.rows] = g
        y = self.y0 - G.unsqueeze(1) * self.m0
        mask = self.m0.clone()
        mask[self.rows, aa_r] = 0.0                            # ref becomes the new WT (drop self)
        mask[self.rows, self.wtcol] = 1.0                      # original WT becomes a mutation
        y[self.rows, self.wtcol] = -g                          #   with ddG' = 0 - g = -g
        aa_idx = self.aa_idx0.clone()
        aa_idx[self.rows] = aa_r                               # node's native residue := ref (new WT)
        return y, mask, aa_idx


class TrainRefShiftSampler:
    """Per-step reference-shift of the FoldX-saturation TRAIN batch (no KD). For each spec-selected
    antibody residue in the batch, the new "WT" is drawn from the residue's TOP-`top_frac` point
    mutations BY ddG (the weakest binders) with P prop. exp(BLOSUM62(WT,ref)/temp); all that
    residue's ddGs shift by -ddG(ref), its input aa_idx becomes the ref, the ref column is dropped
    (new WT self) and the original WT enters as a mutation at -ddG(ref). Re-drawn every step.

    Selection (which residues) is the fixed precomputed spec (cache/train_shift_spec.json, built by
    data_prep/build_train_shift_spec.py): antibody-side residues, >=4.5A apart, cap by ab type."""

    def __init__(self, spec_path: str, device, temp: float = 1.0, top_frac: float = 0.3):
        self.device = device
        self.temp = float(temp)
        self.top_frac = float(top_frac)
        self.spec = json.loads(Path(spec_path).read_text())   # {cid: {"sel":[node_idx,...], ...}}
        self.BL = blosum62_matrix()                            # [20,20] numpy
        self.n_cid = len(self.spec)

    def apply(self, b: dict, rng: np.random.Generator):
        """Return (y, aa_idx, mask) clones of the train batch with selected antibody residues
        freshly re-referenced. Rows not selected are untouched."""
        y = b["y"].detach().clone().float()
        aa_idx = b["aa_idx"].detach().clone()
        mask = b["mask"].detach().clone().float()
        cids = list(b["cids"])
        counts = torch.bincount(b["batch"], minlength=len(cids))
        offsets = (torch.cumsum(counts, 0) - counts).tolist()
        # gather selected (flat) rows present in this batch
        rows = []
        for gi, cid in enumerate(cids):
            rec = self.spec.get(cid)
            if not rec:
                continue
            off = int(offsets[gi]); n = int(counts[gi])
            for nd in rec["sel"]:
                r = off + int(nd)
                if 0 <= int(nd) < n:
                    rows.append(r)
        if not rows:
            return y, aa_idx, mask
        rows_t = torch.tensor(rows, dtype=torch.long, device=self.device)
        yr = y[rows_t].cpu().numpy()                # [R,20] ddG grid
        mr = mask[rows_t].cpu().numpy()             # [R,20]
        wt = aa_idx[rows_t].cpu().numpy()           # [R] WT idx (0..20; 20=X)
        new_y = yr.copy(); new_m = mr.copy(); new_aa = wt.copy()
        for i in range(len(rows)):
            w = int(wt[i])
            meas = np.where(mr[i] > 0)[0]
            meas = meas[meas != w]                  # candidate mutations (exclude WT self)
            if meas.size == 0:
                continue
            dd = yr[i, meas]
            k_top = max(1, int(np.ceil(self.top_frac * meas.size)))
            top = meas[np.argsort(-dd, kind="stable")[:k_top]]   # highest-ddG (weakest binders)
            if w < 20:
                logw = self.BL[w, top] / max(self.temp, 1e-9)
            else:                                   # WT unknown (X): uniform over top
                logw = np.zeros(len(top), dtype=np.float32)
            logw -= logw.max()
            p = np.exp(logw); p /= p.sum()
            ref = int(top[rng.choice(len(top), p=p)])
            g = float(yr[i, ref])
            new_y[i, meas] = yr[i, meas] - g        # shift measured cells by -g
            new_m[i, ref] = 0.0                     # ref = new WT self -> drop
            new_y[i, w] = -g; new_m[i, w] = 1.0     # original WT -> mutation at -g
            new_aa[i] = ref
        y[rows_t] = torch.from_numpy(new_y).to(self.device)
        mask[rows_t] = torch.from_numpy(new_m).to(self.device)
        aa_idx[rows_t] = torch.from_numpy(new_aa).to(aa_idx.dtype).to(self.device)
        return y, aa_idx, mask
