#!/usr/bin/env python3
"""End-to-end ΔΔG scoring for one antibody-antigen complex, from a PDB file.

Everything between a structure and a per-mutation ΔΔG table happens here: the interface residue
graph is derived from the PDB with the same rule the model was trained on, ProteinMPNN supplies the
inverse-folding node feature, and the distogram head is decoded into a table of predicted ΔΔG.

    python score.py --pdbfile complex.pdb --ab_chains H,L --ag_chains A --out ddg.csv

The weights default to the shipped model in ckpt/ (the mean of 4 members x 5 folds). With
--multi_mut the same run also scores whole variants: a variant's ΔΔG is the CONVOLUTION of its
per-mutation distributions, not a sum of point estimates. Each row reports both read-outs of that
distribution -- E[ΔΔG], and the stabilizing partial expectation E[ΔΔG < T].
The variant table is a DIFFERENT model from the per-substitution table: the multi read-out is the
default member alone, end to end. See --multi_single_weights.

SELF-CONTAINED ON PURPOSE. The cache builders (jinddg/data/) and the analysis helpers are not part
of the shipped package, so the featurisation and the distogram convolution are implemented here
rather than imported. The only inputs are this repo, the weights, and a ProteinMPNN clone.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.fft import irfft, next_fast_len, rfft
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jinddg import config as C                                              # noqa: E402
from jinddg.dataset import (_mpnn_logp, _mpnn_model, attach_if, attach_mpnn,  # noqa: E402
                            collate, to_device)
from jinddg.evaluation.multi_mut_data import attach_geom, build_combo_arrays  # noqa: E402
from jinddg.model import build_model, expected_ddg_from_logits              # noqa: E402

# The node rule the model was trained on: a residue is an interface node when its CA is within
# 10 A of the other side's CA, OR any non-hydrogen atom is within 6 A of the other side.
NODE_HEAVY, NODE_CA = 6.0, 10.0
EDGE_CUTOFF = 4.5                 # edge rule
CONTEXT_RADIUS = 6.0              # the _ctx6 generation appends a 6 A shell around the targets

# The released weights. Default <repo>/ckpt, so a bare run in a checkout that has them scores the
# default model; JINDDG_CKPT_DIR moves it, so one unpacked copy on shared storage serves every
# checkout and every pipeline job.
CKPT_DIR = Path(os.environ.get("JINDDG_CKPT_DIR") or Path(__file__).resolve().parent / "ckpt")
SINGLE_CKPTS = str(CKPT_DIR / "single_mut" / "*" / "fold*.pt")
# The MULTI read-out is the default member alone, end to end -- see --multi_single_weights.
MULTI_SINGLE_CKPTS = str(CKPT_DIR / "single_mut" / C.DEFAULT_MEMBER / "fold*.pt")
MULTI_CKPT_GLOB = str(CKPT_DIR / "multi_mut" / "fold*.pt")
BB = ("N", "CA", "C", "O")
DX = 0.05                         # composition grid (A of ddG); fine enough that the composed mean
                                  # equals the sum of component means to float precision
DEFAULT_STAB_THRESH = -0.1        # T in the stabilizer read-out E[ddG < T]


# --------------------------------------------------------------------------- #
# PDB -> residue graph
# --------------------------------------------------------------------------- #

def read_pdb(pdb: Path) -> "OrderedDict":
    """-> {(chain, resseq): {"aa": one-letter, "atoms": {name: xyz}}} in file order.

    Only the 20 standard residues survive. altloc keeps the first occurrence of each atom name, and
    hydrogens are dropped so the 6 A heavy-atom test matches the training rule."""
    res: "OrderedDict" = OrderedDict()
    for ln in open(pdb):
        if not ln.startswith("ATOM"):
            continue
        aa = C.THREE_TO_ONE.get(ln[17:20].strip())
        if aa is None:
            continue
        if ln[16] not in (" ", "A"):
            continue
        # Residues are keyed by (chain, resSeq) with no insertion code, so H100 and H100A would
        # merge into one node carrying the first residue's identity and both their atoms. Kabat and
        # Chothia numbering put insertion codes in exactly the loop we care about most, CDR-H3, so
        # refuse the file rather than score a residue that does not exist.
        if ln[26] != " ":
            site = f"{ln[21]}{ln[22:26].strip()}"
            raise SystemExit(
                f"{pdb}: residue {site}{ln[26]} carries an insertion code. Residues are keyed by "
                f"(chain, residue number), so {site}{ln[26]} would silently merge with {site}. "
                f"Renumber the structure sequentially before scoring (e.g. `pdb_reres` from "
                f"pdb-tools) and map the output positions back yourself.")
        key = (ln[21], int(ln[22:26]))
        e = res.setdefault(key, {"aa": aa, "atoms": OrderedDict()})
        name = ln[12:16].strip()
        # Drop hydrogens -- the training interface rule is heavy-atom. The element column decides
        # when it is filled; when it is blank (older and MD-derived files) fall back to the name,
        # where PDB v2 puts the H in second place: "1HB", "2HG1". Missing that pattern would let
        # hydrogens into the 6 A contact test and the 4.5 A edge distances, moving every number.
        if (ln[76:78].strip() == "H" or name[:1] == "H"
                or (name[:1].isdigit() and name[1:2] == "H")):
            continue
        e["atoms"].setdefault(name, (float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    if not res:
        raise SystemExit(f"{pdb}: no standard-residue ATOM records read")
    return res


def build_graph(cid: str, pdb: Path, ab: list, ag: list, keep_sites: set,
                context_radius: float = CONTEXT_RADIUS):
    """Interface graph: target nodes (indices 0..n_core-1) ++ a context shell.

    Targets are the interface residues by the training rule, UNION `keep_sites` (so a site named in
    --multi_mut is always addressable even if it sits just outside the interface). Context nodes
    feed message passing but carry mask=0, so they can never be scored."""
    res = read_pdb(pdb)
    side_of = {k: ("ab" if k[0] in ab else "ag" if k[0] in ag else None) for k in res}
    unknown = {k[0] for k in res if side_of[k] is None}
    keys = [k for k in res if side_of[k] is not None and "CA" in res[k]["atoms"]]
    if not keys:
        raise SystemExit(f"no residues on chains {ab} / {ag}; chains present: "
                         f"{sorted({k[0] for k in res})}")

    def cross_within(cut: float, ca_only: bool) -> set:
        xyz, owner = [], []
        for k in keys:
            atoms = [res[k]["atoms"]["CA"]] if ca_only else list(res[k]["atoms"].values())
            for v in atoms:
                xyz.append(v); owner.append(k)
        xyz = np.asarray(xyz, float)
        hit = set()
        pairs = cKDTree(xyz).query_pairs(r=cut, output_type="ndarray")
        for i, j in pairs:
            ki, kj = owner[i], owner[j]
            if side_of[ki] != side_of[kj]:
                hit.add(ki); hit.add(kj)
        return hit

    iface = cross_within(NODE_HEAVY, False) | cross_within(NODE_CA, True)
    targets = [k for k in keys if k in iface or k in keep_sites]
    if not targets:
        raise SystemExit("no interface residues found -- are --ab_chains / --ag_chains correct?")

    ctx: list = []
    if context_radius and context_radius > 0:
        txyz, sel = [], set(targets)
        for k in targets:
            txyz.extend(res[k]["atoms"].values())
        tree = cKDTree(np.asarray(txyz, float))
        for k in keys:
            if k in sel:
                continue
            av = np.asarray(list(res[k]["atoms"].values()), float)
            if len(tree.query_ball_point(av, r=context_radius, return_length=True).nonzero()[0]):
                ctx.append(k)
    nodes = targets + ctx
    n_core = len(targets)

    xyz2, own2 = [], []
    for i, k in enumerate(nodes):
        for v in res[k]["atoms"].values():
            xyz2.append(v); own2.append(i)
    xyz2 = np.asarray(xyz2, float); own2 = np.asarray(own2)
    best: dict = {}
    pr = cKDTree(xyz2).query_pairs(r=EDGE_CUTOFF, output_type="ndarray")
    if pr.size:
        a2, b2 = own2[pr[:, 0]], own2[pr[:, 1]]
        mm = a2 != b2
        dd = np.linalg.norm(xyz2[pr[mm, 0]] - xyz2[pr[mm, 1]], axis=1)
        for u, v, dist in zip(a2[mm], b2[mm], dd):
            lo, hi = (int(u), int(v)) if u < v else (int(v), int(u))
            if (lo, hi) not in best or dist < best[(lo, hi)]:
                best[(lo, hi)] = float(dist)
    if not best:
        raise SystemExit(f"graph has no edges at {EDGE_CUTOFF} A -- the structure is probably "
                         f"not a complex")

    side = np.array([0 if side_of[k] == "ab" else 1 for k in nodes], dtype=np.int64)
    ei = torch.tensor([[lo, hi] for lo, hi in best], dtype=torch.long).t().contiguous()
    ea = torch.tensor([[dist, 1.0 if side[lo] != side[hi] else 0.0]
                       for (lo, hi), dist in best.items()], dtype=torch.float32)
    n = len(nodes)
    d = {"cid": cid, "num_nodes": n, "label_version": 2, "n_core": n_core,
         "aa_idx": torch.tensor([C.aa_to_idx(res[k]["aa"]) for k in nodes], dtype=torch.long),
         "side": torch.from_numpy(side),
         "pos": torch.tensor([res[k]["atoms"]["CA"] for k in nodes], dtype=torch.float32),
         "edge_index": torch.cat([ei, ei.flip(0)], 1), "edge_attr": torch.cat([ea, ea], 0),
         "y": torch.full((n, C.N_TARGETS), C.IGNORE_INDEX, dtype=torch.int8),
         "mask": torch.zeros((n, C.N_TARGETS), dtype=torch.float32),
         "node_chain": [k[0] for k in nodes], "node_label_seq": [k[1] for k in nodes],
         "node_side": [side_of[k] for k in nodes], "node_aa": [res[k]["aa"] for k in nodes]}
    return d, len(iface), len(best), sorted(unknown)


def build_mpnn_struct(cid: str, pdb: Path, ab: list, ag: list) -> dict:
    """ProteinMPNN encoder inputs over the whole complex, ab chains then ag chains, with the
    standard +100 residue-index gap between chains."""
    res = read_pdb(pdb)
    order = list(ab) + list(ag)
    by_chain = defaultdict(list)
    for k in res:
        if k[0] in order and all(b in res[k]["atoms"] for b in BB):
            by_chain[k[0]].append(k)
    X, aa, ridx, cenc, seq_map = [], [], [], [], {}
    off, row = 0, 0
    for ci, ch in enumerate(order):
        for j, k in enumerate(sorted(by_chain[ch], key=lambda t: t[1])):
            X.append([res[k]["atoms"][b] for b in BB])
            aa.append(C.aa_to_idx(res[k]["aa"]))
            ridx.append(off + j); cenc.append(ci + 1)
            seq_map[k] = row; row += 1
        off += len(by_chain[ch]) + 100
    return {"cid": cid, "X": torch.tensor(X, dtype=torch.float32),
            "aa": torch.tensor(aa, dtype=torch.long),
            "residue_idx": torch.tensor(ridx, dtype=torch.long),
            "chain_enc": torch.tensor(cenc, dtype=torch.long),
            "mask": torch.ones(len(aa), dtype=torch.float32), "seq_map": seq_map}


def build_if(struct: dict, ab: list, ag: list, dev: str) -> dict:
    """bound + unbound inverse-folding log-probs. `unbound` re-runs each partner block on its own
    (VH+VL stay together), reusing the bound coordinates -- nothing is refolded. The model reads
    both, and their difference is what isolates the BINDING contribution of a substitution."""
    model = _mpnn_model(dev)
    X = struct["X"].to(dev); mask = struct["mask"].to(dev)
    ridx = struct["residue_idx"].to(dev); cenc = struct["chain_enc"].to(dev)
    bound = _mpnn_logp(model, X, mask, ridx, cenc)
    inv = {row: ch for (ch, _ls), row in struct["seq_map"].items()}
    chain_of = [inv[i] for i in range(X.shape[0])]
    unbound = torch.zeros(X.shape[0], 20, dtype=torch.float32)
    for grp in (set(ab), set(ag)):
        sel = torch.tensor([c in grp for c in chain_of], dtype=torch.bool, device=X.device)
        if sel.sum():
            unbound[sel.nonzero(as_tuple=True)[0].cpu()] = _mpnn_logp(
                model, X[sel], mask[sel], ridx[sel], cenc[sel])
    return {"cid": struct["cid"], "bound": bound, "unbound": unbound,
            "seq_map": struct["seq_map"], "feat_version": 1,
            "n_chains": int(cenc.max()), "unbound_mode": "2block"}


def featurise(pdb: Path, ab: list, ag: list, keep_sites: set, dev: str, quiet: bool = False):
    """PDB -> (graph dict on CPU, collated batch on device, virtual-CB coords on device)."""
    cid = pdb.stem
    d, n_iface, n_edge, unknown = build_graph(cid, pdb, ab, ag, keep_sites)
    if unknown and not quiet:
        print(f"[score] ignoring chains not named in --ab_chains/--ag_chains: {unknown}")
    struct = build_mpnn_struct(cid, pdb, ab, ag)
    iflog = build_if(struct, ab, ag, dev)
    # attach_mpnn / attach_if own the gather into graph-node order; hand them the freshly built
    # features through `path` so that logic is reused rather than reimplemented here.
    with tempfile.TemporaryDirectory() as td:
        mp, ip = Path(td) / "mpnn.pt", Path(td) / "if.pt"
        torch.save(struct, mp); torch.save(iflog, ip)
        attach_mpnn(d, cid, dms=True, required=True, path=mp)
        attach_if(d, cid, dms=True, required=True, want_unbound=True, path=ip)
    attach_geom(d)
    if not quiet:
        print(f"[score] {cid}: {d['n_core']} interface targets (+{d['num_nodes'] - d['n_core']} "
              f"context), {n_edge} edges, {n_iface} residues at the interface")
    b = to_device(collate([d]), dev)
    return d, b, d["cb_pos"].to(dev).float()


# --------------------------------------------------------------------------- #
# distogram composition: a variant's ddG distribution = conv of the per-mutation distributions
# --------------------------------------------------------------------------- #

def to_grid(prob, centers, lo: float, n: int, dx: float = DX) -> np.ndarray:
    """Resample a discrete distribution onto a uniform grid, SPLITTING each bin's mass linearly
    between its two neighbouring grid points. Nearest-bin rounding would merge centres and shift
    mass by up to dx/2 per term, and those shifts add across a convolution; splitting preserves
    both the total mass and the first moment exactly."""
    out = np.zeros(n)
    pos = (np.asarray(centers, float) - lo) / dx
    i0 = np.floor(pos).astype(int)
    w1 = pos - i0
    np.add.at(out, np.clip(i0, 0, n - 1), np.asarray(prob, float) * (1 - w1))
    np.add.at(out, np.clip(i0 + 1, 0, n - 1), np.asarray(prob, float) * w1)
    s = out.sum()
    return out / s if s > 0 else out


def compose(dists, dx: float = DX):
    """dists = [(prob, centers), ...] -> (grid, pmf) of their sum, by one rfft per term."""
    los = [float(np.min(c)) for _p, c in dists]
    his = [float(np.max(c)) for _p, c in dists]
    lo, hi = sum(los), sum(his)
    span = max(int(np.ceil((hi - lo) / dx)) + 2, 2)
    per = [int(np.ceil((h - l) / dx)) + 2 for l, h in zip(los, his)]
    nfft = next_fast_len(span + sum(per))
    acc = None
    for (p, c), l, m in zip(dists, los, per):
        g = to_grid(p, c, l, m, dx)
        F = rfft(g, nfft)
        acc = F if acc is None else acc * F
    pmf = irfft(acc, nfft)[:span]
    pmf = np.clip(pmf, 0, None)
    s = pmf.sum()
    if s > 0:
        pmf /= s
    return lo + np.arange(span) * dx, pmf


def mean_of(grid, pmf) -> float:
    return float((grid * pmf).sum())


def pexp_below(grid, pmf, T: float) -> float:
    """E[ddG < T] = sum of c*p over the bins whose representative c is below T. kcal/mol, negative,
    more negative = more stabilizing. This is the stabilizer read-out; it is NOT a probability."""
    m = np.asarray(grid) < T
    return float((np.asarray(grid)[m] * np.asarray(pmf)[m]).sum())


# --------------------------------------------------------------------------- #
# mutation specs
# --------------------------------------------------------------------------- #

TOKEN = re.compile(r"^(?:(?P<chain>[A-Za-z0-9]):)?(?P<wt>[A-Z])(?P<pos>-?\d+)(?P<mt>[A-Z])$")


def parse_variant(spec: str) -> list:
    """'G50A_E51R_P100G' or 'H:G50A_L:E51R' -> [(chain|None, pos, wt, mt), ...]"""
    out = []
    for tok in spec.split("_"):
        m = TOKEN.match(tok.strip())
        if not m:
            raise SystemExit(f"--multi_mut: cannot parse {tok!r}. Expected <WT><pos><MT>, "
                             f"optionally chain-qualified as H:G50A, joined by '_'.")
        out.append((m["chain"], int(m["pos"]), m["wt"], m["mt"]))
    if not out:
        raise SystemExit(f"--multi_mut: empty spec {spec!r}")
    return out


def resolve_site(d: dict, chain, pos: int, wt: str) -> int:
    """(chain, pos, wt) -> graph node index, refusing to guess.

    The wild-type letter is verified against the structure, so a spec written against a different
    numbering fails here instead of silently scoring the wrong residue."""
    hits = [i for i in range(d["n_core"])
            if d["node_label_seq"][i] == pos and (chain is None or d["node_chain"][i] == chain)]
    if not hits:
        near = sorted({(d["node_chain"][i], d["node_label_seq"][i], d["node_aa"][i])
                       for i in range(d["n_core"])
                       if abs(d["node_label_seq"][i] - pos) <= 2})
        raise SystemExit(f"residue {chain or '?'}:{pos} is not a scorable node. "
                         f"Nearby nodes: {near[:8]}")
    if len(hits) > 1:
        cand = [(d["node_chain"][i], d["node_label_seq"][i], d["node_aa"][i]) for i in hits]
        raise SystemExit(f"residue {pos} is ambiguous across chains {cand}. "
                         f"Qualify it, e.g. {cand[0][0]}:{wt}{pos}<MT>.")
    i = hits[0]
    if d["node_aa"][i] != wt:
        raise SystemExit(f"{d['node_chain'][i]}:{pos} is {d['node_aa'][i]} in the structure, "
                         f"not {wt} -- check the numbering of your mutation spec.")
    return i


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #

def manifest_single_count():
    """How many single-mutation checkpoints the release has, or None if there is no manifest."""
    try:
        m = json.loads((CKPT_DIR / "MANIFEST.json").read_text())
        return sum(len(folds) for folds in m["single_mut"]["members"].values())
    except Exception:
        return None


def verify_weights() -> int:
    """sha256 every released checkpoint against MANIFEST.json. Catches a truncated or partial
    download, which otherwise scores with however many folds happened to arrive."""
    man = CKPT_DIR / "MANIFEST.json"
    if not man.exists():
        raise SystemExit(f"no MANIFEST.json under {CKPT_DIR}. Unpack the released weights there, "
                         f"or point JINDDG_CKPT_DIR at a directory that has them.")
    m = json.loads(man.read_text())
    want = {CKPT_DIR / "single_mut" / mem / f"{fold}.pt": rec
            for mem, folds in m["single_mut"]["members"].items() for fold, rec in folds.items()}
    want.update({CKPT_DIR / "multi_mut" / f"{fold}.pt": rec
                 for fold, rec in m["multi_mut"]["folds"].items()})
    missing = [p for p in want if not p.exists()]
    corrupt = [p for p, rec in want.items()
               if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != rec["sha256"]]
    for p in sorted(missing):
        print(f"MISSING  {p}")
    for p in sorted(corrupt):
        print(f"CORRUPT  {p}")
    print(f"[verify] {len(want) - len(missing) - len(corrupt)}/{len(want)} checkpoints match {man}")

    # The deployed epoch is recorded twice -- per file in MANIFEST.json, per member in
    # model.yaml -- and they are read by different code paths, so check they still agree.
    drift = [f"{mem}: train.yaml {C.member_epoch(mem)} vs MANIFEST {ep}"
             for mem, ep in m["single_mut"]["epochs"].items()
             if mem in C.MEMBER_EPOCHS and int(ep) != C.member_epoch(mem)]
    if int(m["multi_mut"]["epoch"]) != C.MULTI_MUT_EPOCH:
        drift.append(f"multi_mut: train.yaml {C.MULTI_MUT_EPOCH} vs "
                     f"MANIFEST {m['multi_mut']['epoch']}")
    unknown = sorted(set(m["single_mut"]["epochs"]) - set(C.MEMBER_EPOCHS))
    for d in drift:
        print(f"EPOCH    {d}")
    if unknown:
        print(f"EPOCH    members in MANIFEST but not in train.yaml: {unknown}")
    if not drift and not unknown:
        depl = {k: C.member_epoch(k) for k in sorted(C.MEMBER_EPOCHS)}
        print(f"[verify] deployed epochs agree with train.yaml: {depl}, "
              f"multi_mut {C.MULTI_MUT_EPOCH}")
    return 1 if (missing or corrupt or drift or unknown) else 0


def expand_weights(patterns, flag: str = "--single_ddG_weights") -> list:
    """Glob the checkpoint patterns. An empty match is fatal: the released weights are not in the
    repository, so this is the first thing a fresh checkout hits."""
    out = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        if not hits:
            raise SystemExit(
                f"{flag}: nothing matches {p!r}.\n"
                f"The weights are released separately. Download the archive and unpack it so that\n"
                f"  {CKPT_DIR}\n"
                f"holds single_mut/<member>/fold{{0..4}}.pt and multi_mut/fold{{0..4}}.pt, or set\n"
                f"JINDDG_CKPT_DIR to a directory that already has them. See the README.")
        out.extend(hits)
    return out


def bins_of(ck: dict, nb: int):
    """-> (edges, centers) for a checkpoint, from the bin scheme IT was trained with.

    Never defaulted: a checkpoint scored against the wrong scheme returns plausible numbers on the
    wrong scale, silently. dist_bins ignores lo/hi for a named scheme."""
    data = ck.get("config", {}).get("data", {})
    scheme = data.get("bin_scheme")
    if not scheme:
        raise SystemExit("checkpoint does not record data.bin_scheme -- refusing to guess it")
    # lo/hi are read only by the "uniform" scheme; a named one carries its own edges.
    edges, centers = C.dist_bins(scheme, data.get("dist_lo", 0.0), data.get("dist_hi", 0.0), nb)
    return edges, centers, scheme


@torch.no_grad()
def single_distograms(ckpts: list, b: dict, dev: str, quiet: bool = False):
    """-> (prob [L,20,n_bins] averaged over members, centers, edges).

    Averaging the DISTRIBUTIONS is what the shipped single read-out does: the 4-member mean, not a
    mean of decoded scalars."""
    acc, centers, edges, nb, seen = None, None, None, None, None
    for p in ckpts:
        ck = torch.load(p, map_location=dev, weights_only=False)
        m = build_model(ck["model_kwargs"]).to(dev)
        # strict: a key mismatch means the file is not the model it claims to be. Loading it
        # loosely would leave the unmatched modules randomly initialised and score anyway.
        m.load_state_dict(ck["model_state"], strict=True); m.eval()
        nt = int(ck["model_kwargs"].get("n_targets", C.N_TARGETS))
        nb = int(ck["model_kwargs"]["n_classes"])
        edges, centers, scheme = bins_of(ck, nb)
        # Averaging distributions across members is only defined on a shared bin grid.
        if seen is not None and scheme != seen:
            raise SystemExit(f"members disagree on bin_scheme: {seen} vs {scheme}")
        seen = scheme
        h = m.encode(b)
        lg = m.head(h).view(-1, nt, nb)
        pr = torch.softmax(lg, -1)
        acc = pr if acc is None else acc + pr
        if not quiet:
            print(f"[score] single member: {Path(p).parent.name}/{Path(p).name}")
    if not quiet:
        print(f"[score] {len(ckpts)} checkpoints averaged; bin scheme {seen} ({nb} bins)")
    return (acc / len(ckpts)).cpu().numpy(), np.asarray(centers, float), edges


@torch.no_grad()
def epsilon_residual(ckpt: str, d: dict, b: dict, cb, variants: list, dev: str, centers):
    """-> (residual pmf [Q, n_res_bins], residual centers).

    ONLY the residual comes from this checkpoint. Its own single track is read too -- the head was
    trained conditioned on it, so `residual_logits` must see it -- but it is NOT what the variant
    is composed from: epistasis training moved that track, and composing it would be a different
    decomposition from the one the paper reports. The composed singles are the pristine backbone's
    (--multi_single_weights)."""
    from jinddg.model.model_multi_mut import PairformerEpi
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    mm = PairformerEpi(**ck["model_kwargs"]).to(dev)
    mm.load_state_dict(ck["model_state"], strict=True); mm.eval()
    combos = [([i for i, _a in v], [a for _i, a in v]) for v in variants]
    arr, _ = build_combo_arrays(combos, 0, dev)
    wt = b["aa_idx"]
    h, s, lg = mm.encode_single(b, return_logits=True)
    z = mm.pair_reps(h, d, wt, b["side"], dev)
    rl, _sum_s = mm.residual_logits(s, z, wt, cb, arr)
    pr = torch.softmax(rl, -1).cpu().numpy() if rl.numel() else None
    # The epsilon checkpoint carries no config block, so the bin scheme is the singles'. Same
    # scheme by construction: the head is warm-started from the default member. A bin-count
    # mismatch means it is not the matching generation, so stop rather than compose two grids.
    if lg.shape[-1] != len(centers):
        raise SystemExit(f"epsilon head has {lg.shape[-1]} bins, singles have {len(centers)}")
    return pr, np.asarray(mm.res_centers, float)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Predict ddG for every interface substitution of an antibody-antigen complex.")
    ap.add_argument("--pdbfile", help="the antibody-antigen complex (required unless --verify_weights)")
    ap.add_argument("--ab_chains", help="antibody chain ids, e.g. H,L")
    ap.add_argument("--ag_chains", help="antigen chain ids, e.g. A")
    ap.add_argument("--single_ddG_weights", nargs="+", metavar="CKPT", default=[SINGLE_CKPTS],
                    help="single-mutation checkpoints; globs allowed. The default is every "
                         "shipped member, which IS the read-out: the 4-member ensemble mean.")
    ap.add_argument("--multi_ddG_weights", default=None, metavar="CKPT",
                    help=f"epsilon-head checkpoint, used only with --multi_mut; without it a "
                         f"variant is the convolution of its independent mutations. Pass "
                         f"{MULTI_CKPT_GLOB} to use a shipped fold.")
    ap.add_argument("--multi_single_weights", nargs="+", metavar="CKPT",
                    default=[MULTI_SINGLE_CKPTS],
                    help="the SINGLE-mutation checkpoints a variant is composed from; globs "
                         "allowed. Defaults to the default member's five folds, because the "
                         "multi read-out is that ONE member end to end -- not the 4-member "
                         "ensemble the per-substitution table uses.")
    ap.add_argument("--multi_mut", action="append", default=[], metavar="SPEC",
                    help="a variant, e.g. G50A_E51R_P100G (repeatable). Chain-qualify an "
                         "ambiguous position as H:G50A.")
    ap.add_argument("--out", default="ddg.csv", help="per-substitution table")
    ap.add_argument("--multi_out", default=None,
                    help="per-variant table (default: <out stem>_multi.csv)")
    ap.add_argument("--stab_thresh", type=float, nargs="+", default=None, metavar="T",
                    help=f"report the stabilizer score E[ddG < T] at these thresholds "
                         f"(default: {DEFAULT_STAB_THRESH}, the selection score the model was "
                         f"evaluated with).")
    ap.add_argument("--antibody_only", action="store_true",
                    help="score only antibody-side residues (default: both sides)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--verify_weights", action="store_true",
                    help="sha256 the checkpoints under the weights directory against its "
                         "MANIFEST.json, report any missing or corrupt file, and exit")
    a = ap.parse_args()

    if a.verify_weights:
        return verify_weights()
    for need in ("pdbfile", "ab_chains", "ag_chains"):
        if getattr(a, need) is None:
            ap.error(f"--{need} is required (unless --verify_weights)")

    pdb = Path(a.pdbfile)
    if not pdb.exists():
        raise SystemExit(f"{pdb}: no such file")
    ab = [c for c in a.ab_chains.replace(",", " ").split() if c]
    ag = [c for c in a.ag_chains.replace(",", " ").split() if c]
    if set(ab) & set(ag):
        raise SystemExit(f"--ab_chains and --ag_chains overlap: {sorted(set(ab) & set(ag))}")
    variants_spec = [parse_variant(s) for s in a.multi_mut]

    # Resolve the weights BEFORE featurising: a missing checkpoint is the common first-run failure
    # and ProteinMPNN takes far longer than a glob, so there is no reason to make the user wait for
    # it only to be told the weights are not there.
    ckpts = expand_weights(a.single_ddG_weights)
    # The read-out is the MEAN over the whole ensemble, so a partial unpack does not fail -- it
    # quietly averages whatever arrived and reports a different model's number.
    if a.single_ddG_weights == [SINGLE_CKPTS]:
        n_want = manifest_single_count()
        if n_want is not None and len(ckpts) != n_want:
            raise SystemExit(
                f"found {len(ckpts)} single-mutation checkpoints under {CKPT_DIR}, but "
                f"MANIFEST.json lists {n_want}. The read-out is their mean, so a partial set is a "
                f"different model. Run `score.py --verify_weights` to see what is missing.")

    # sites named in --multi_mut are forced into the target set before the graph is built
    keep = {(ch, pos) for v in variants_spec for (ch, pos, _w, _m) in v if ch is not None}
    d, b, cb = featurise(pdb, ab, ag, keep, a.device)

    prob, centers, edges = single_distograms(ckpts, b, a.device, quiet=False)
    ev = expected_ddg_from_logits(torch.from_numpy(np.log(np.clip(prob, 1e-12, None))),
                                 centers=centers).numpy()          # [L,20] E[ddG]

    # E[ddG < T] sums over bins whose CENTRE is below T, so a threshold at or below the lowest
    # centre selects nothing and the score is 0 for every cell -- silently.
    if a.stab_thresh is None:
        a.stab_thresh = [DEFAULT_STAB_THRESH]
    floor = float(np.min(centers))
    dead = [T for T in a.stab_thresh if T <= floor]
    if dead:
        print(f"[score] warning: {dead} lie at or below the lowest bin centre ({floor:g}); their "
              f"single-substitution columns are 0 for every cell by construction")

    # ---- per-substitution table -------------------------------------------------------------- #
    rows = []
    for i in range(d["n_core"]):
        if a.antibody_only and d["node_side"][i] != "ab":
            continue
        wt = d["node_aa"][i]
        for j, mt in enumerate(C.AA_ORDER):
            if mt == wt:                       # the WT self-column is masked everywhere
                continue
            # straight off the bins, which is the definition; no composition grid involved
            pex = [pexp_below(centers, prob[i, j], T) for T in a.stab_thresh]
            rows.append([d["node_chain"][i], d["node_label_seq"][i], wt, mt,
                         round(float(ev[i, j]), 4), d["node_side"][i]]
                        + [round(t, 4) for t in pex])
    hdr = ["chain", "position", "wt_aa", "mt_aa", "pred_ddg", "side"] + \
          [f"e_ddg_lt_{T:g}" for T in a.stab_thresh]
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)
    print(f"[score] wrote {a.out}  ({len(rows)} substitutions over {d['n_core']} residues)")
    # The sum steps at the bin CENTRES, so two thresholds that select the same bins give the same
    # single-substitution column. They still differ for variants, where convolution fills the grid.
    sel = {tuple(np.flatnonzero(np.asarray(centers) < T)) for T in a.stab_thresh}
    if len(sel) < len(a.stab_thresh):
        print("[score] note: some thresholds select the same bins, so their single-substitution "
              "columns are identical (they differ for variants)")

    if not variants_spec:
        return 0

    # ---- per-variant table ------------------------------------------------------------------- #
    resolved = []
    for spec in variants_spec:
        v = []
        for (ch, pos, wt, mt) in spec:
            i = resolve_site(d, ch, pos, wt)
            v.append((i, C.aa_to_idx(mt)))
        if len({i for i, _ in v}) != len(v):
            raise SystemExit("a variant names the same residue twice")
        resolved.append(v)

    # A variant is composed from the DEFAULT MEMBER's singles, not from the ensemble that produced
    # the table above -- the deployed multi read-out is that one member end to end. So a variant's
    # additive_ddg does NOT equal the sum of its mutations' pred_ddg rows, by construction.
    mck = expand_weights(a.multi_single_weights, "--multi_single_weights")
    comp_prob, comp_cen, _e = single_distograms(mck, b, a.device, quiet=True)
    print(f"[score] variant singles: {len(mck)} checkpoint(s) from "
          f"{Path(mck[0]).parent.name}/ (the multi read-out is the default member alone, so "
          f"additive_ddg is not the sum of the table's pred_ddg rows)")

    eps_pr = eps_cen = None
    if a.multi_ddG_weights:
        eps_pr, eps_cen = epsilon_residual(
            a.multi_ddG_weights, d, b, cb, resolved, a.device, comp_cen)
        print(f"[score] epsilon head: {Path(a.multi_ddG_weights).parent.name}"
              f"/{Path(a.multi_ddG_weights).name}")
        # epsilon is a sum over PAIRS, so a 1-mutation variant has none -- but the head still emits
        # a zero-mean, non-zero-WIDTH residual that widens the variant. Out of the trained domain.
        if any(len(v) < 2 for v in resolved):
            print("[score] warning: the epsilon head is trained on |M| >= 2 (it gains at n >= 3). "
                  "For a 1-mutation variant, drop --multi_ddG_weights and read the "
                  "per-substitution table instead.")
    else:
        print("[score] no --multi_ddG_weights: variants scored as independent mutations "
              "(convolution only, no epistasis term)")

    mrows = []
    for q, (spec, v) in enumerate(zip(a.multi_mut, resolved)):
        dists = [(comp_prob[i, j], comp_cen) for i, j in v]
        add = float(sum(expected_ddg_from_logits(
            torch.from_numpy(np.log(np.clip(comp_prob[i, j], 1e-12, None)))[None],
            centers=comp_cen).item() for i, j in v))
        if eps_pr is not None and q < len(eps_pr):
            dists = dists + [(eps_pr[q], eps_cen)]
        grid, pmf = compose(dists)
        mrows.append([spec, len(v), round(add, 4), round(mean_of(grid, pmf), 4)]
                     + [round(pexp_below(grid, pmf, T), 4) for T in a.stab_thresh])
    mhdr = ["variant", "n_mut", "additive_ddg", "pred_ddg"] + \
           [f"e_ddg_lt_{T:g}" for T in a.stab_thresh]
    mout = a.multi_out or str(Path(a.out).with_name(Path(a.out).stem + "_multi.csv"))
    with open(mout, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(mhdr); w.writerows(mrows)
    print(f"[score] wrote {mout}  ({len(mrows)} variant(s))")
    for r in mrows:
        print("        " + "  ".join(f"{h}={x}" for h, x in zip(mhdr, r)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
