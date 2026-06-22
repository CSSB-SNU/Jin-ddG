#!/usr/bin/env python3
"""ProteinMPNN (dauparas/ProteinMPNN, NOT LigandMPNN) per-mutation ddG proxy.

Unsupervised, structure-conditioned. For each complex we run ProteinMPNN's
`conditional_probs` (p(s_i | all OTHER native residues + backbone), i.e. interface-aware
because the antigen chain is part of the conditioning context) to get a [L,21] log-prob
grid, then for each DMS mutation:

    ddG_proxy = logP(wt_aa) - logP(mt_aa)        (higher = mt less likely = destabilizing)

which matches the exp_ddg sign convention. leak=False (no ddG training set).

Position alignment: ProteinMPNN concatenates chains as masked+visible, each chain's
residues in PDB order. We set ALL present chains as masked (scored), rebuild
(chain,resseq)->position by reading the cleaned PDB's CA records in the same order, then
ASSERT the decoded native residue == wt_aa at every benchmark position (fail loud).

Run in ligandmpnn_env (torch runtime only); the model code+weights are ProteinMPNN's.

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    /home/psh/.conda/envs/ligandmpnn_env/bin/python -m bench.predict_proteinmpnn \
    --model v_48_020 --out bench/per_model/proteinmpnn.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config as C
from bench.lib.build_extra_pdb import resolve_pdb
from bench.lib.rows import build_rows

REPO = Path(__file__).resolve().parent / "repos" / "ProteinMPNN"
sys.path.insert(0, str(REPO))
from protein_mpnn_utils import ProteinMPNN, parse_PDB, tied_featurize  # noqa: E402

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
A2I = {a: i for i, a in enumerate(ALPHABET)}
CHAIN_ALPHABET = (list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                  + list("abcdefghijklmnopqrstuvwxyz") + [str(i) for i in range(300)])


def load_model(model_name: str, device):
    ckpt_path = REPO / "vanilla_model_weights" / f"{model_name}.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    model = ProteinMPNN(ca_only=False, num_letters=21, node_features=128, edge_features=128,
                        hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                        augment_eps=0.0, k_neighbors=ckpt["num_edges"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def score_complex(model, pdb_path: Path, device, seed: int = 0):
    """Return ({(chain,resseq): logp[21]}, native_seq_by_pos) for one complex."""
    pdb_dict_list = parse_PDB(str(pdb_path))
    pdb = pdb_dict_list[0]
    present = [c for c in CHAIN_ALPHABET if f"seq_chain_{c}" in pdb]   # parse order
    chain_dict = {pdb["name"]: (present, [])}                          # all masked, none visible
    (X, S, mask, lengths, chain_M, chain_encoding_all, _ll, _vl, _ml, _mcl,
     chain_M_pos, _omit, residue_idx, _dih, *_rest) = tied_featurize(
        [pdb], device, chain_dict, None, None, None, None, None, ca_only=False)
    torch.manual_seed(seed)
    randn = torch.randn(chain_M.shape, device=device)
    log_p = model.conditional_probs(X, S, mask, chain_M * chain_M_pos, residue_idx,
                                    chain_encoding_all, randn, False)[0].cpu().numpy()  # [L,21]
    S0 = S[0].cpu().numpy()
    # parse_PDB_biounits enumerates EVERY resseq from min..max per chain (missing ones are
    # gap-filled with 'X'), chains concatenated in CHAIN_ALPHABET order. Cleaned PDBs carry
    # label_seq integer numbering with NO insertion codes (verified), so position within a
    # chain = (resseq - min_resseq). Rebuild the contiguous map and key2pos by resseq.
    rng = {}                                   # chain -> (min_rs, max_rs)
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM"):
            ch = line[21]
            if ch in present:
                rs = int(line[22:26])
                lo, hi = rng.get(ch, (rs, rs))
                rng[ch] = (min(lo, rs), max(hi, rs))
    key2pos, base = {}, 0
    for c in present:
        lo, hi = rng[c]
        for rs in range(lo, hi + 1):
            key2pos[(c, rs)] = base + (rs - lo)
        base += hi - lo + 1
    assert base == log_p.shape[0], f"{pdb['name']}: {base} positions != {log_p.shape[0]}"
    return log_p, S0, key2pos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="v_48_020")
    ap.add_argument("--out", default="bench/per_model/proteinmpnn.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pred", action="store_true",
                    help="predicted-structure benchmark: rows=bench/pred/rows.csv, "
                         "PDB=bench/pred/inputs/<cid>.pdb")
    a = ap.parse_args()

    import time
    if a.pred:
        df = pd.read_csv("bench/pred/rows.csv")
        pdb_of = lambda cid: Path("bench/pred/inputs") / f"{cid}.pdb"
    else:
        df = build_rows()
        pdb_of = resolve_pdb
    model = load_model(a.model, a.device)
    out_rows = []
    infer_s = 0.0
    for cid, grp in df.groupby("cid"):
        t0 = time.perf_counter()
        log_p, S0, key2pos = score_complex(model, pdb_of(cid), a.device)
        infer_s += time.perf_counter() - t0
        for r in grp.itertuples(index=False):
            key = (r.chain, int(r.label_seq))
            p = key2pos.get(key)
            ddg = float("nan")
            if p is not None:
                assert ALPHABET[S0[p]] == r.wt_aa, (
                    f"{cid} {key}: native {ALPHABET[S0[p]]} != WT {r.wt_aa}")
                ddg = float(log_p[p, A2I[r.wt_aa]] - log_p[p, A2I[r.mt_aa]])
            out_rows.append({"cid": cid, "node_idx": int(r.node_idx), "aa_idx": int(r.aa_idx),
                             "ddg": ddg, "leak": False, "ckpt": f"proteinmpnn_{a.model}"})
        print(f"[mpnn] {cid}: scored {len(grp)} mutations", flush=True)
    out = pd.DataFrame(out_rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    n_hit = out.ddg.notna().sum()
    print(f"[mpnn] wrote {len(out)} rows ({n_hit} scored) -> {a.out}")

    from scipy.stats import spearmanr, pearsonr
    m = df.merge(out, on=["cid", "node_idx", "aa_idx"])
    meas = m[(m.exp_status == "measured") & m.ddg.notna()]
    print(f"[mpnn] pooled (measured n={len(meas)}): "
          f"Spearman={spearmanr(meas.ddg, meas.exp_ddg).correlation:+.3f}  "
          f"Pearson={pearsonr(meas.ddg, meas.exp_ddg)[0]:+.3f}")
    nc = df.cid.nunique()
    print(f"[speed] proteinmpnn: {nc} complexes, {infer_s:.1f}s fwd, "
          f"{infer_s*1000/nc:.1f} ms/complex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
