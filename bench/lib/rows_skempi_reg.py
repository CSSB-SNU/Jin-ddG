"""RDE pseudo-label row universe over the SKEMPI leak-free graphs (cache/skempi/graphs_reg).

One row per (cid, node, non-WT target AA) = saturation over every SKEMPI interface/mutated node,
addressed by (chain, label_seq, wt_aa, mt_aa) like the DMS/foldx rows so bench.predict_rde scores
them with the same RDE-Network inference. Chains come from the graph's node_side (partner 0/1);
the structure is the RDE-cleaned SKEMPI PDB (C.SKEMPI_PDB_DIR/<pdbid>.pdb via split_partners)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config as C

COLS = ["cid", "chain", "label_seq", "wt_aa", "mt_aa", "node_idx", "aa_idx"]


def split_partners(cid: str):
    """'1CSE_E_I' -> (pdbid='1CSE', side_of={'E':0,'I':1}). Inlined from
    data_prep.build_skempi_graphs to avoid its gemmi import in the RDE env."""
    parts = cid.split("_")
    pdbid, p1, p2 = parts[0], parts[1], parts[2]
    side = {ch: 0 for ch in p1}
    side.update({ch: 1 for ch in p2})
    return pdbid, side


def _load(cid: str) -> dict:
    p = C.SKEMPI_REG_GRAPH_CACHE / f"{cid}.pt"
    try:
        return torch.load(p, map_location="cpu", weights_only=False)
    except TypeError:                                 # older torch (RDE env) has no weights_only
        return torch.load(p, map_location="cpu")


def skempi_reg_cids() -> list[str]:
    return sorted(p.stem for p in C.SKEMPI_REG_GRAPH_CACHE.glob("*.pt"))


def skempi_ab_ag(cid: str) -> tuple[list[str], list[str]]:
    """(ligand_chains=partner1, receptor_chains=partner0) from the graph's per-node partner
    index d['side'] (0/1, set from the #Pdb chain groups in build_skempi_graphs)."""
    d = _load(cid)
    s0, s1 = [], []
    for ch, side in zip(d["node_chain"], d["side"].tolist()):
        tgt = s1 if int(side) == 1 else s0
        if ch not in tgt:
            tgt.append(ch)
    return s1, s0


def skempi_pdb(cid: str) -> Path:
    pdbid, _ = split_partners(cid)
    return C.SKEMPI_PDB_DIR / f"{pdbid}.pdb"


def build_skempi_reg_rows(cid: str) -> pd.DataFrame:
    """Saturation rows (all non-WT target AAs) for one SKEMPI cid."""
    d = _load(cid)
    n = int(d["num_nodes"])
    chains, lss, aas = d["node_chain"], d["node_label_seq"], d["node_aa"]
    rows = []
    for i in range(n):
        wt = aas[i]
        for aa in range(C.N_TARGETS):
            if C.AA_ORDER[aa] == wt:                  # skip WT self-column (no WT->WT)
                continue
            rows.append({"cid": cid, "chain": chains[i], "label_seq": int(lss[i]),
                         "wt_aa": wt, "mt_aa": C.AA_ORDER[aa],
                         "node_idx": int(i), "aa_idx": int(aa)})
    return pd.DataFrame(rows, columns=COLS)
