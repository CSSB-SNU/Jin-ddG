"""Central configuration for the EGNN residue-wise ddG-class model.

Everything the repo itself owns hangs off `HERE`, which is derived from this
file's location -- never hardcode the checkout path.

The EXTERNAL inputs (FoldX output, SKEMPI, the iAlign install) live outside the
checkout and are machine-specific, so each one reads an environment variable and
falls back to the path this project was developed against. Moving the repo, or
running it on another machine, is then a matter of exporting the four vars
listed in `_ext()` rather than editing this file.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Roots
# --------------------------------------------------------------------------- #
# REPOSITORY ROOT, one level above this file: config.py lives in jinddg/ since the 2026-08-31
# restructure, but HERE anchors runs/, figures/, bench/, cache/ and docs/, none of which moved.
# `.parent` alone would have pointed every one of them at jinddg/ -- and the failure is a missing
# file, not a wrong number, only because member_epochs() refuses to guess.
HERE = Path(__file__).resolve().parent.parent
CONFIG_DIR = HERE / "configs"        # the YAML config + data tables


def _ext(env: str, default: str) -> Path:
    """An EXTERNAL data root: `$<env>` if set, else the development default.

    Deliberately does NOT check existence -- most consumers touch only one of
    these roots, and failing at import time because an unrelated dataset is
    absent would make the package unusable for everything else.
    """
    return Path(os.environ.get(env) or default)


FOLDX = _ext("MLDDG_FOLDX", "/home/psh/FoldX")

GRAPH_DIR = FOLDX / "data" / "graph_residue"        # input interface graphs (<cid>.pt)
COMPLEX_DIR = FOLDX / "data" / "complexes"          # <cid>.pdb (label_seq numbering) + <cid>.json
DDG_SAT_TSV = FOLDX / "results" / "ddg_saturation.tsv"  # full saturation (all 20 AA)
CDR_CLUSTER = FOLDX / "data" / "cdr_cluster.tsv"    # complex_id -> cluster_rep (leakage control)
DMS_CSV = FOLDX / "data" / "dms_point_mutations.csv"
DMS_EXP_DIR = FOLDX / "data" / "dms_exp"

# Every prepared input the model reads -- graphs, labels, IF logits, splits. It was hardcoded to the
# scratch filesystem this project was developed on, which made the package unusable anywhere else;
# it is the ONE path a recipient must set. Falls back to <repo>/cache, so a fresh clone works with
# no environment at all, and then to the development location if that is what is actually there.
_DEV_CACHE = Path("/public_data02/psh/affinity_cache")
CACHE_DIR = (Path(os.environ["MLDDG_CACHE"]) if os.environ.get("MLDDG_CACHE")
             else _DEV_CACHE if _DEV_CACHE.exists() else HERE / "cache")

# --------------------------------------------------------------------------- #
# GRAPH GENERATION NAMESPACE (env MLGRAPH_NS)                                   #
# --------------------------------------------------------------------------- #
# ""       the original generation: a graph's nodes ARE its prediction targets.
# "_ctx6"  the context-shell generation: the SAME target nodes (identical set and
#          identical ORDER, so every stored `node_idx` stays valid) plus, APPENDED
#          after them, every residue within 6 A (heavy atom) of a target node.
#          Context nodes carry y=IGNORE / mask=0, so they feed message passing but
#          never the loss or the DMS eval -- a target residue at the edge of the
#          graph no longer has to be predicted without its surroundings.
# Every graph-cache constant below is suffixed, so ONE env var routes every
# consumer (they all read C.GRAPH_CACHE / C.dms_graph_path() etc. directly).
# if_logits / mpnn_struct are NOT suffixed: they are keyed by (chain, label_seq)
# over the FULL structure, so one cache serves both generations.
GRAPH_NS = os.environ.get("MLGRAPH_NS", "")

# RESULTS namespace (env MLRUN_NS), a SEPARATE axis from the graph namespace above.
# Until 2026-08-29 the two were one variable, because every data change had also changed the
# graphs. The ctx6_nogipr campaign broke that assumption: it drops an antibody and bounds n_mut, so
# it must READ cache/graphs_ctx6 unchanged while WRITING its own figure/bench/prediction tree.
# Unset => "" => every path is byte-identical to before, so nothing existing moves.
RUN_NS = os.environ.get("MLRUN_NS", "")
if RUN_NS and not RUN_NS.startswith("_"):
    raise ValueError(f"MLRUN_NS must be '' or start with '_', got {RUN_NS!r}")
if GRAPH_NS not in ("", "_ctx6"):
    raise ValueError(f"MLGRAPH_NS must be '' or '_ctx6', got {GRAPH_NS!r}")

GRAPH_CACHE = CACHE_DIR / f"graphs{GRAPH_NS}"       # augmented graphs (coords+feat+label+mask)
DMS_REG_GRAPH_CACHE = CACHE_DIR / f"dms_graphs_reg{GRAPH_NS}"  # DMS graphs w/ CONTINUOUS ΔΔG y for
DMS_GRAPH_CACHE = CACHE_DIR / f"dms_graphs{GRAPH_NS}"   # expanded EVAL graphs for DMS complexes:
#   interface nodes (ab+ag) PLUS every DMS-scanned CDR residue, so the DMS eval can
#   cover all scanned residues (not just interface). Training still uses GRAPH_CACHE.
EXTRA_DIR = CACHE_DIR / "extra"                     # complexes built here (not in SAbDab/FoldX)
EXTRA_CIF = EXTRA_DIR / "cif"
SPLIT_JSON = CACHE_DIR / "split.json"
DMS_LABELS_JSON = CACHE_DIR / "dms_labels.json"
# reg (regression) mode: DMS val labels carry continuous ΔΔG (measured only, non_binding
# dropped). FoldX train target is the continuous ΔΔG looked up from the saturation TSV at
# load time (no new cache).
REG_DMS_LABELS_JSON = CACHE_DIR / "dms_labels_reg.json"
REG_GRAPH_CACHE = CACHE_DIR / f"graphs_reg{GRAPH_NS}"   # FoldX train graphs, y = CONTINUOUS ΔΔG
# Per-fold LEAK-FREE self-label caches: graphs_modelpred_f{n} = best-model fold_n's OWN grid
# predictions (NOT the 5-fold ensemble). Training modelpred fold_n on graphs_modelpred_f{n} never
# sees fold_n's held-out antigen DMS (fold_n excluded it from L2RW meta), so the self-distillation
# is fully leak-free. Selected by data.label_source=modelpred_self (fold-matched per cv_fold).


# Per-cid FULL-complex backbone structure. Built for the retired MPNNDist backbone; still built and
# still read, because dataset.attach_mpnn feeds it to the Pairformer epsilon head.
# parsed by -m jinddg.data.build_mpnn_struct (BA-DDG parse_biopython_structure) -> X[L,4,3]
# (N/CA/C/O), aa[L], residue_idx[L], chain_enc[L], mask[L], seq_map{(chain,label_seq):full_idx}.
# `node_to_full` is computed at load time from each graph's node_chain/node_label_seq, so ONE
# struct cache serves both train (graphs_reg) and DMS-eval graph node orders.
MPNN_STRUCT_CACHE = CACHE_DIR / "mpnn_struct"
# Pretrained soluble ProteinMPNN (k_neighbors=48, 0.20 train backbone noise). It produces the
# IF-logit node feature the default model depends on, and it is NOT part of this package -- it is a
# third-party repo + weights. The default location is the clone used on this machine; a deployed
# user points JINDDG_MPNN_REPO at their own clone instead. dataset.compute_if_logits loads it and
# raises with these paths named when it is absent.
MPNN_REPO = Path(os.environ.get("JINDDG_MPNN_REPO", "")) if os.environ.get("JINDDG_MPNN_REPO") \
    else HERE / "bench" / "repos" / "ProteinMPNN"
MPNN_WEIGHTS = MPNN_REPO / "soluble_model_weights" / "v_48_020.pt"


def mpnn_struct_path(cid: str) -> "Path":
    return MPNN_STRUCT_CACHE / f"{cid}.pt"


# ProteinMPNN inverse-folding per-residue log-probs (data_prep/build_if_logits.py): the FULL
# ProteinMPNN (encoder+decoder, soluble v_48_020) `unconditional_probs` -> structure-only
# log P(aa | structure) over the 20 standard AAs (column j == log P(AA_ORDER[j])).
#   bound[L,20]   : whole complex (partner-chain context included)
#   unbound[L,20] : each chain run isolated (bound coords reused, partners removed from kNN; NO
#                   refolding). ΔLLR(bound-unbound) isolates the binding contribution.
# Leak-free fixed featurizer (no labels) -> built once, shared across all CV folds.
# Stores seq_map (same as mpnn_struct) so dataset.attach_if maps graph nodes -> full rows.
IF_LOGITS_CACHE = CACHE_DIR / "if_logits"


def if_logits_path(cid: str) -> "Path":
    return IF_LOGITS_CACHE / f"{cid}.pt"


# general_protein: 41k FoldX-saturation general protein-protein dimers (same interface binding-ΔΔG
# format as SAbDab FoldX). Inputs (graph_residue/<cid>.pt skeletons, complexes/<cid>.{pdb,json}
# residue_map, ddg_saturation.tsv) are already in cache/general_protein. Build into DEDICATED gp
# caches so the SAbDab caches stay untouched; trained as a UNION via data.label_source=foldx+gp.
GENERAL_PROTEIN_DIR = CACHE_DIR / "general_protein"
GP_GRAPH_DIR = GENERAL_PROTEIN_DIR / "graph_residue"   # input interface skeletons (exist)
GP_COMPLEX_DIR = GENERAL_PROTEIN_DIR / "complexes"     # <cid>.pdb + <cid>.json residue_map (exist)
GP_DDG_SAT_TSV = GENERAL_PROTEIN_DIR / "ddg_saturation.tsv"  # continuous ΔΔG (exists)
GP_GRAPH_CACHE = GENERAL_PROTEIN_DIR / f"graphs{GRAPH_NS}"        # prepared graphs (to build)
GP_REG_GRAPH_CACHE = GENERAL_PROTEIN_DIR / f"graphs_reg{GRAPH_NS}"  # continuous-ΔΔG graphs (to build)



# Suffix for anything that is a MODEL OUTPUT rather than a model input: our predictions depend on
# both axes, so they must be keyed on both. Graph/feature caches (pred_multi_graphs, ext_graphs,
# eval_graphs) stay on GRAPH_NS alone -- the nogipr revision reuses the ctx6 graphs unchanged, and
# re-keying them would mean rebuilding tens of GB for no reason.
GEN_NS = f"{GRAPH_NS}{RUN_NS}"
RUNS_DIR = HERE / "runs"
# Weights of the CURRENT generation. Follows BOTH axes: the graph namespace picks the generation,
# MLRUN_NS picks the data revision within it (ctx6 -> ctx6_nogipr). Evaluation harnesses used to
# hardcode "runs/ctx6", which silently scores last revision's checkpoints under this revision's
# label -- the exact failure the agseq40 migration hit. Unset MLRUN_NS => runs/ctx6, unchanged.
RUNS_GEN = RUNS_DIR / (("agseq40" if GRAPH_NS == "" else GRAPH_NS.lstrip("_")) + RUN_NS)

# Figure/report root for the CURRENT model generation. The live one is the context-shell generation
# (MLGRAPH_NS=_ctx6 -> figures/agseq40_wcontext/); the no-context `figures/agseq40/` tree was deleted
# 2026-08-28 with the rest of that generation, so a script run WITHOUT the env var now writes into an
# empty directory instead of overwriting real outputs. Scripts must use this instead of
# `HERE / "figures"`. Benchmark leaves keep their own STANDING home under bench_v2/.
# It follows GRAPH_NS for the same reason the caches do: a figure produced from the context-shell
# graphs must not land in -- let alone overwrite -- the no-context generation's directory.
FIG_DIR = HERE / "figures" / (("agseq40" if GRAPH_NS == "" else "agseq40_wcontext") + RUN_NS)
# THE benchmark root. Half the tree used to reach it as `HERE / "bench_v2"` -- the repo-root
# SYMLINK -- which writes wherever the link happens to point no matter what namespace the process
# is in. Every driver goes through this name now, so the results axis actually holds.
BENCH_V2 = FIG_DIR / "bench_v2"

# The generation the repo currently CALLS the default (user 2026-08-29): ctx6 graphs, nogipr data
# revision. Kept as data rather than prose so a driver can assert it instead of trusting that
# whoever launched it exported the right pair.
DEFAULT_GENERATION = ("_ctx6", "_nogipr")


def assert_default_generation(who: str = "") -> None:
    """Hard-fail unless this process is in the DEFAULT generation.

    The failure this exists to stop is not a crash, it is a SUCCESS: both retired trees
    (`runs/ctx6/`, `figures/agseq40_wcontext/`) are still on disk, so a driver launched without
    MLRUN_NS reads last revision's weights, writes a plausible number, and exits 0. That has
    happened repeatedly in this repo and is only ever caught by noticing the number much later.

    Call it at the top of anything that produces a manuscript figure or table. Namespace-agnostic
    tools (cache builders, one-off probes) must NOT call it -- they are legitimately run in both.
    """
    got, want = (GRAPH_NS, RUN_NS), DEFAULT_GENERATION
    if got != want:
        raise SystemExit(
            f"[generation] {who or 'this driver'} refuses to run outside the default generation.\n"
            f"  active : MLGRAPH_NS={GRAPH_NS!r} MLRUN_NS={RUN_NS!r} -> {FIG_DIR}\n"
            f"  default: MLGRAPH_NS={want[0]!r} MLRUN_NS={want[1]!r}\n"
            f"  fix    : export MLGRAPH_NS={want[0]} MLRUN_NS={want[1]}")



# Per-model benchmark prediction CSVs. Suffixed by generation for the same reason as pred_dump():
# the figure scripts read `ext_flu_ours.csv` / `epi_ours_ens_multi.csv` by fixed name, so an
# unsuffixed directory made the context-shell benchmarks re-plot the no-context predictions (43 of
# 71 shared outputs came out byte-identical). Third-party arms (BA-DDG, RDE, Prompt-DDG, ...) do
# not depend on our graphs, so the _ctx6 directory links to them rather than duplicating them.
PER_MODEL_DIR = HERE / "bench" / f"per_model{GRAPH_NS}{RUN_NS}"


def pred_dump(name: str) -> Path:
    """A cached MODEL-PREDICTION dump (not a graph), suffixed by the graph generation.

    These sit directly under CACHE_DIR and were never namespaced, so both generations resolved to
    the same file: the context-shell figure run silently re-plotted the no-context predictions
    (perab_scatter_ours.png came out byte-identical). Route every prediction dump through here.
    """
    stem, dot, ext = name.rpartition(".")
    return CACHE_DIR / (f"{stem}{GRAPH_NS}{RUN_NS}{dot}{ext}" if dot else f"{name}{GRAPH_NS}{RUN_NS}")

DMS_ANTIGEN_CLUSTER_JSON = CACHE_DIR / "dms_antigen_cluster.json"  # {cid: ag_cluster} for DMS complexes
IALIGN_ABAG_DIR = CACHE_DIR / "ialign_abag"                       # analysis/ialign_abag_clusters.py workspace
IALIGN_SCORES_DMS_TSV = IALIGN_ABAG_DIR / "ialign_scores_dms.tsv"  # '<cid1>\t<cid2>\t<IS-score>' append-only;
IS_SCORE_THRESHOLD = 0.3
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# SKEMPI v2 fine-tuning. Train graphs are built per chain-resolved #Pdb complex
# (two partners -> side 0/1), interface nodes PLUS every SKEMPI-mutated residue.
# Single-point ddG (= RT*ln(Aff_mut/Aff_wt)) -> 3-class labels in the SAME [N,20]
# y/mask grid as FoldX (consumed by the existing head + masked_emd_loss). DMS stays
# val/eval; DMS complexes whose antigen is >=40% seq-id to a SKEMPI antigen are
# dropped from val (leak control). The SKEMPI PDBs are RDE-cleaned, so mutations are
# mapped via the `Mutation(s)_cleaned` column (matches the PDB author numbering).
# --------------------------------------------------------------------------- #
SKEMPI_CSV = _ext("MLDDG_SKEMPI_CSV", "/home/psh/skempi_v2.csv")                       # ';'-delimited
# the overlap-check workspace also holds the cleaned PDBs, so it is defined here rather than in the
# mmseqs block below -- SKEMPI_PDB_DIR would otherwise forward-reference it
SKEMPI_OVERLAP_DIR = _ext("MLDDG_SKEMPI_OVERLAP", "/home/psh/skempi_overlap_check")
SKEMPI_PDB_DIR = SKEMPI_OVERLAP_DIR / "PDBs"       # <PDBID>.pdb (cleaned)
SKEMPI_DIR = CACHE_DIR / "skempi"
SKEMPI_GRAPH_CACHE = SKEMPI_DIR / f"graphs{GRAPH_NS}"   # <#Pdb>.pt train graphs (FoldX-graph schema)
SKEMPI_REG_GRAPH_CACHE = SKEMPI_DIR / f"graphs_reg{GRAPH_NS}"  # leak-free SKEMPI graphs, CONTINUOUS y
SKEMPI_EXTRA_DIR = SKEMPI_DIR / "extra"               # <#Pdb>.json residue_map 
SKEMPI_MANIFEST = SKEMPI_DIR / "manifest.txt"         # kept #Pdb cids, one per line
SKEMPI_DMS_EXCLUDE_JSON = SKEMPI_DIR / "dms_exclude.json"  # DMS cids to drop from val (40% leak)
# L2RW meta-val pools (build_skempi_metaval.py): full leak-free pool (all PPI types) and
# the antibody-antigen subset (Hold_out_type contains 'AB/AG') used by meta_val_source=dms+skempi
SKEMPI_METAVAL_LABELS = SKEMPI_DIR / "metaval_labels.json"
SKEMPI_METAVAL_MANIFEST = SKEMPI_DIR / "metaval_manifest.txt"
SKEMPI_METAVAL_ABAG_LABELS = SKEMPI_DIR / "metaval_abag_labels.json"
SKEMPI_METAVAL_ABAG_MANIFEST = SKEMPI_DIR / "metaval_abag_manifest.txt"
def skempi_graph_path(cid: str) -> Path:
    return SKEMPI_GRAPH_CACHE / f"{cid}.pt"


# --------------------------------------------------------------------------- #
# Label thresholds (ddG in kcal/mol). raw -1/0/+1 -> CE class 0/1/2.
#   ddG <  DDG_LO            -> stabilizing   (raw -1, class 0)
#   DDG_LO <= ddG < DDG_HI   -> neutral       (raw  0, class 1)
#   ddG >= DDG_HI            -> destabilizing (raw +1, class 2)
# --------------------------------------------------------------------------- #
DDG_LO = -0.85
DDG_HI = 0.85
# DMS-scale 3-class cutoffs (ord3dms mode): DMS ΔΔG is on a different scale than FoldX, so
# the DMS labels use these (stab<0, neutral [0,1), destab>=1) while FoldX keeps DDG_LO/HI.
DDG_LO_DMS = 0.0
DDG_HI_DMS = 1.0
N_CLASSES = 3
N_TARGETS = 20          # mutation axis = the 20 standard AAs (WT slot masked per residue)
IGNORE_INDEX = -100

# Experimental ddG from DMS: ddG = -RT * ln(relative_affinity); RT at 298 K.
RT = 0.593

CLASS_NAMES = ["stabilizing", "neutral", "destabilizing"]

# --------------------------------------------------------------------------- #
# Data tables (configs/bins.yaml, configs/dms.yaml)                            #
#                                                                              #
# These are DATA, not code: fitted bin edges and the DMS roster. They were ~130 lines of literals
# in the middle of this file, which is what made it unreadable. Loaded once at import; a consumer
# still just reads C.DIST_BIN_SCHEMES / C.DMS_PDB as before.
# --------------------------------------------------------------------------- #
def _table(name: str) -> dict:
    import yaml
    p = CONFIG_DIR / f"{name}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing -- it holds the {name} tables config.py used to inline")
    return yaml.safe_load(p.read_text()) or {}


DIST_BIN_SCHEMES = _table("bins")
_DMS = _table("dms")
DMS_PDB: dict = _DMS["pdb"]                   # antibody dir -> PDB id (None = no structure)
DMS_TARGET: dict = _DMS["target"]             # antibody -> antigen (keeps same-antigen abs together)
DMS_CID_OVERRIDE: dict = _DMS["cid_override"]  # complexes built locally, not from the FoldX cache
EPISTASIS_AB_ORDER: list = _DMS["epistasis_ab_order"]   # fixed per-antibody panel order
EXCLUDE_CIDS = set(_DMS["exclude_cids"])           # FoldX scFv builder bug -> coincident nodes
EXCLUDE_DMS_ABS = set(_DMS["exclude_dms_abs"])     # dropped from the EXPERIMENTAL side only;
EXCLUDE_DMS_CIDS = set(_DMS["exclude_dms_cids"])   # the FoldX pseudo-labels still carry them

def ddg_to_class(ddg: float, lo: float | None = None, hi: float | None = None) -> int:
    """ddG (kcal/mol) -> class. Default ordinal 3-band {stab0/neutral1/destab2} at
    DDG_LO/DDG_HI. lo/hi override the cutoffs (ord3dms mode uses DDG_LO_DMS/DDG_HI_DMS so
    the DMS labels sit on their own scale while FoldX keeps DDG_LO/DDG_HI)."""
    lo = DDG_LO if lo is None else lo
    hi = DDG_HI if hi is None else hi
    if ddg < lo:
        return 0
    if ddg >= hi:
        return 2
    return 1


# --------------------------------------------------------------------------- #
# Graph-level dG head = a SCALAR binding-strength score trained by margin ranking
# (no classification). The score is learned to INCREASE with weaker binding:
#   train value = FoldX WT binding dG (kcal/mol; higher dG = weaker = larger Kd)
#   val   value = log10(experimental Kd in M); higher = weaker
# Pairs are formed only between samples >= DG_PAIR_MIN_FOLD-fold apart in affinity.
# In FoldX-dG units a F-fold Kd ratio is RT*ln(F) kcal/mol; in log10(Kd) it is log10(F).
# --------------------------------------------------------------------------- #
import math as _math


# --------------------------------------------------------------------------- #
# Amino-acid vocabulary (index for nn.Embedding). 'X'/unknown -> 20.
# --------------------------------------------------------------------------- #
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ORDER)}
AA_X_IDX = 20
N_AA = 21

def dist_bins(scheme: str, lo: float, hi: float, n_classes: int):
    """Return (edges, centers) for a distogram bin scheme.
      "uniform": edges = linspace(lo,hi,n_classes+1), centers = bin midpoints  (edges=None sentinel
                 for the loss so it keeps the fast floor-binning path).
      "nu24"/"nu15": the hardcoded non-uniform arrays above (edges is a real list -> bucketize path).
    Returns edges as None for uniform (loss uses lo/hi floor), else a list of len n_classes+1."""
    if scheme == "uniform":
        w = (hi - lo) / n_classes
        centers = [lo + (i + 0.5) * w for i in range(n_classes)]
        return None, centers
    s = DIST_BIN_SCHEMES[scheme]
    assert len(s["edges"]) - 1 == n_classes == len(s["centers"]), \
        f"bin_scheme={scheme} has {len(s['edges'])-1} bins but n_classes={n_classes}"
    return list(s["edges"]), list(s["centers"])

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def aa_to_idx(aa: str) -> int:
    return AA_TO_IDX.get(aa, AA_X_IDX)


# Upper bound (INCLUSIVE) on mutations per variant for multi-mutation training AND evaluation.
# One constant instead of the six scattered CLI defaults that previously disagreed -- the published
# artifacts were tagged `_nmut2to10` while the manuscript text said "2 <= n_mut <= 9".
MULTI_MAX_NMUT = 9


def dms_graph_path(cid: str) -> Path:
    """Graph used for DMS eval: the expanded one if built, else the interface graph."""
    p = DMS_GRAPH_CACHE / f"{cid}.pt"
    return p if p.exists() else GRAPH_CACHE / f"{cid}.pt"


def complex_json_path(cid: str) -> Path:
    """Locate a complex's JSON: FoldX-built first, then locally-built extras."""
    p = COMPLEX_DIR / f"{cid}.json"
    return p if p.exists() else EXTRA_DIR / f"{cid}.json"


def complex_pdb_path(cid: str) -> Path:
    p = COMPLEX_DIR / f"{cid}.pdb"
    return p if p.exists() else EXTRA_DIR / f"{cid}.pdb"


def resolve_cid(pdb: str) -> str | None:
    """Resolve a PDB id to its cached complex_id by globbing GRAPH_DIR.

    Returns the single matching <cid> (without .pt), or None if not cached.
    Raises if a PDB maps to multiple cached complexes (caller must disambiguate).
    """
    if not pdb:
        return None
    hits = sorted(glob.glob(str(GRAPH_DIR / f"{pdb.lower()}_*.pt")))
    if not hits:
        return None
    if len(hits) > 1:
        raise ValueError(
            f"PDB {pdb} maps to multiple cached complexes: "
            f"{[os.path.basename(h) for h in hits]}; disambiguate explicitly."
        )
    return Path(hits[0]).stem


def dms_antibody_cids() -> dict[str, str]:
    """antibody_dir -> complex_id, for every DMS antibody whose prepared graph
    exists (FoldX-cached SAbDab structures + locally-built extras)."""
    out = {}
    for ab, pdb in DMS_PDB.items():
        cid = DMS_CID_OVERRIDE.get(ab)
        if cid is None:
            if pdb is None:
                continue
            try:
                cid = resolve_cid(pdb)
            except ValueError:
                cid = None
        if ab in EXCLUDE_DMS_ABS or cid in EXCLUDE_DMS_CIDS:
            continue
        if cid is not None and (GRAPH_CACHE / f"{cid}.pt").exists():
            out[ab] = cid
    return out


def dms_reg_cids() -> list[str]:
    """Every DMS complex with a continuous-ΔΔG eval graph, MINUS the DMS-side exclusions.

    -m jinddg.train.train_model_single_mut builds its CV folds from the CACHE, not from DMS_PDB -- the cache is the ground truth
    for "which complexes actually have graphs". There are four such fold-construction sites, so the
    glob lives here: an exclusion added to EXCLUDE_DMS_CIDS cannot survive in one of them unnoticed.
    """
    return sorted(p.stem for p in DMS_REG_GRAPH_CACHE.glob("*.pt")
                  if p.stem not in EXCLUDE_DMS_CIDS)


def ensure_extra_dirs() -> None:
    for d in (EXTRA_DIR, EXTRA_CIF):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Run configuration (YAML file + dataclasses + CLI overrides).
# Bare dataclass defaults reproduce the OLD alanine-only v3 behaviour (mutation_mode=ala,
# label_mode=ord3, n_classes=3); the shipped config files (configs/default.yaml, ...) override them.
# --------------------------------------------------------------------------- #
from dataclasses import asdict, dataclass, field, fields, is_dataclass  # noqa: E402



@dataclass
class DataCfg:
    if_autobuild: bool
    mutation_mode: str
    train_source: str
    label_mode: str
    dist_lo: float
    dist_hi: float
    bin_scheme: str
    label_source: str


@dataclass
class ModelCfg:
    dim: int
    layers: int
    edge_dim: int
    update_coords: bool
    dropout: float
    n_targets: int
    n_classes: int
    pool_readout: bool
    pool_readout_pool: str
    use_if: bool
    if_unbound: bool


@dataclass
class TrainCfg:
    epochs: int
    lr: float
    weight_decay: float
    batch_size: int
    loss: str
    huber_stab_weight: float
    huber_stab_thresh: float
    stab_rank_weight: float
    stab_rank_thresh: float
    stab_rank_margin: float
    stab_rank_neg_cap: int
    gamma: float
    alpha: bool
    alpha_power: float
    select_metric: str
    select_on: str
    patience: int
    save_epoch_ckpts: bool
    num_workers: int
    seed: int
    init_ckpt: str
    init_ckpt_partial: bool
    use_metalearn: bool
    meta_lr: float
    meta_val_batch: int
    meta_val_source: str
    meta_val_cap: int
    meta_val_balance: bool
    meta_val_alpha: bool
    meta_weight_unit: str
    meta_weight_mode: str
    meta_temp: float
    meta_method: str
    cv_folds: int
    cv_fold: int
    dms_keep_clusters: str


@dataclass
class EvalCfg:
    split: str


@dataclass
class WandbCfg:
    enabled: bool
    project: str
    mode: str


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    wandb: WandbCfg = field(default_factory=WandbCfg)


_ENUMS = {
    "data.mutation_mode": {"ala", "all"},
    "data.train_source": {"foldx", "skempi", "dms", "dms+skempi"},
    "data.label_mode": {"distribution"},
    "data.bin_scheme": {"uniform", "nu24", "nu15"},
    "data.label_source": {"foldx", "foldx+gp"},
    "train.loss": {"distribution_ce", "distribution_emd"},
    "train.select_metric": {"macro_f1", "acc", "auroc_destab", "auroc_stab", "mean_auroc",
                            "spearman", "enrich"},
    "train.meta_weight_unit": {"complex", "entry"},
    "train.meta_val_source": {"dms", "skempi", "dms+skempi"},
    "train.meta_weight_mode": {"l2rw", "softmax"},
    "train.meta_method": {"l2rw"},
    "train.select_on": {"val", "test"},
    "eval.split": {"val", "test", "both"},
    "wandb.mode": {"online", "offline", "disabled"},
}


_SECTIONS = {"data": "DataCfg", "model": "ModelCfg", "train": "TrainCfg",
             "eval": "EvalCfg", "wandb": "WandbCfg"}


def _build_section(cls, d: dict, where: str):
    """Construct one config section, requiring the YAML to supply EVERY field.

    The dataclasses carry no defaults: configs/<section>.yaml is the single place a value lives, so
    a missing key is a real gap rather than something silently filled in from Python. An unknown key
    is equally an error -- that is what catches a setting left behind by a deleted arm."""
    valid = {f.name for f in fields(cls)}
    bad = sorted(set(d) - valid)
    if bad:
        raise ValueError(f"{where}: unknown {cls.__name__} keys {bad}")
    missing = sorted(valid - set(d))
    if missing:
        raise ValueError(f"{where}: missing {cls.__name__} keys {missing} -- every field must be "
                         f"set there (the dataclasses hold no defaults)")
    return cls(**{k: d[k] for k in d})


def load_config(path=None) -> "Config":
    """Build the config from configs/{data,model,train,eval,wandb}.yaml.

    One format, one file per domain. The base files hold the SHIPPED recipe, so a plain run needs no
    --config at all. `path`, when given, is an experiment file overlaid on top of them: it may name
    any subset of sections and keys, and only those are changed. Per-run tweaks still go through
    --set, which is applied after this."""
    import yaml

    def _read(p: Path) -> dict:
        return yaml.safe_load(p.read_text()) or {}

    raw: dict = {}
    for sec in _SECTIONS:
        f = CONFIG_DIR / f"{sec}.yaml"
        if not f.exists():
            raise FileNotFoundError(
                f"{f} missing. The config lives in configs/{{data,model,train,eval,wandb}}.yaml; "
                f"all five are required.")
        raw[sec] = _read(f)
    src = {sec: str(CONFIG_DIR / f"{sec}.yaml") for sec in _SECTIONS}
    if path:                                     # experiment overlay: any subset of sections/keys
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"config not found: {p}")
        for sec, sub in (_read(p) or {}).items():
            if sec not in raw:
                raise ValueError(f"{p}: unknown config section {sec!r}")
            raw[sec].update(sub or {})
            src[sec] = f"{src[sec]} + {p}"
    cfg = Config(**{sec: _build_section(globals()[cls], raw[sec], src[sec])
                    for sec, cls in _SECTIONS.items()})
    _validate(cfg)
    return cfg


def apply_overrides(cfg: "Config", overrides) -> "Config":
    """Apply CLI overrides like 'train.epochs=80' (dotted path, type-coerced)."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"bad override (need section.key=value): {item}")
        dotted, val = item.split("=", 1)
        sec, key = dotted.split(".", 1)
        section = getattr(cfg, sec)
        ftype = {f.name: f.type for f in fields(section)}[key]
        if ftype is bool or ftype == "bool":
            coerced = str(val).lower() in ("1", "true", "yes", "on")
        elif ftype is int or ftype == "int":
            coerced = int(val)
        elif ftype is float or ftype == "float":
            coerced = float(val)
        else:
            coerced = val
        setattr(section, key, coerced)
    _validate(cfg)
    return cfg


def _validate(cfg: "Config") -> None:
    for dotted, allowed in _ENUMS.items():
        sec, key = dotted.split(".")
        v = getattr(getattr(cfg, sec), key)
        if v not in allowed:
            raise ValueError(f"{dotted}={v!r} not in {sorted(allowed)}")


def config_to_dict(cfg: "Config") -> dict:
    return {k: asdict(v) if is_dataclass(v) else v for k, v in asdict(cfg).items()}


def ensure_dirs() -> None:
    for d in (CACHE_DIR, GRAPH_CACHE, RUNS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# GENERATION-AWARE RESOLVERS                                                    #
# --------------------------------------------------------------------------- #
# Benchmark/inference scripts kept hardcoding two things that differ between graph generations --
# the per-member backbone EPOCH and the run-name PREFIX. Eight separate instances shipped wrong
# results or crashed during the ctx6 migration, always silently (a stale epoch simply loads a
# different checkpoint). Resolve both through here instead.

def gen_dir(base: str = "agseq40") -> str:
    """Name of the runs/ (and figures/) subdirectory for the ACTIVE generation.

    Follows BOTH namespace axes, exactly like RUNS_GEN -- `_ctx6` + `_nogipr` -> "ctx6_nogipr".
    It used to key off MLGRAPH_NS alone, which made every caller's DEFAULT point at the previous
    data revision's weights: all 21 call sites use it to build a checkpoint or ε-head glob, so a
    driver run in the nogipr generation would have scored the retired ctx6 heads and said nothing.
    """
    return (base if GRAPH_NS == "" else GRAPH_NS.lstrip("_")) + RUN_NS


def member_epochs(key: str = "e_spearman") -> dict:
    """{member: selected single-mut OOF epoch} for the ACTIVE generation, read from the OOF
    reports rather than hardcoded. Raises if a report is missing -- a guess here is worse than a
    stop, because the wrong epoch silently scores a different model.

    `key` picks WHICH selected epoch: "e_spearman" (bulk, the default) or "e_ef" (stabilizer
    enrichment). The two differ per generation (agseq40 default_nu15 = 18/8, ctx6 = 7/25), and
    checkpoints are pruned to exactly those epochs, so asking for the wrong one raises at load
    time rather than silently scoring a different model."""
    import json as _json
    sweep = {"default_nu15": "d128_L4", "d128L12": "d128_L12",
             "d256L12": "d256_L12", "d384L12": "d384_L12"}
    legacy = {"default_nu15": FIG_DIR / "l2rwsr_l3_oof" / "oof_report.json"}
    out = {}
    for m, sw in sweep.items():
        p = FIG_DIR / "size_sweep" / sw / "oof_report.json"
        if not p.exists() and m in legacy and legacy[m].exists():
            p = legacy[m]
        if not p.exists():
            raise FileNotFoundError(
                f"member_epochs(): {p} missing -- run the OOF sweep for generation "
                f"{GRAPH_NS or '(base)'} before scoring anything")
        rep = _json.loads(p.read_text())
        if key not in rep:
            raise KeyError(f"member_epochs({key!r}): {p} has no {key!r} (keys: {sorted(rep)[:8]})")
        out[m] = int(rep[key])
    return out


def eps_epoch(member: str = "default_nu15", tag: str = "k5") -> int:
    """The SELECTED epsilon-head epoch of the ACTIVE generation, read from its OOF report.

    Companion to member_epochs() for the multi-mutation head. The epoch is the argmax of avg
    per-antibody Spearman (double+multi combined) over every trained epoch, computed leak-free by
    analysis/oof_pairformer_epi.py and written to FIG_DIR/pfepi_oof/oof_{tag}.json.

    It exists because several predictors carried `EPS_EPOCH = 1` as a module constant instead. That
    happened to agree with the selection in both the ctx6 and the nogipr generation, so nothing ever
    failed -- but it is a coincidence, and the day a generation selects a different epoch those
    predictors would score the wrong head and say nothing. Raises rather than guessing.
    """
    import json as _json
    p = FIG_DIR / "pfepi_oof" / (f"oof_{tag}.json" if member == "default_nu15"
                                 else f"oof_{tag}_{member}.json")
    if not p.exists():
        raise FileNotFoundError(
            f"eps_epoch(): {p} missing -- run the epsilon-head OOF sweep for generation "
            f"{GRAPH_NS}{RUN_NS} before scoring anything with it")
    return int(_json.loads(p.read_text())["shared_best"]["e_star"])


def default_run_prefix() -> str:
    """Run-name prefix of the DEFAULT single-mut member (it was renamed between generations)."""
    return "l2rwsr_l3" if GRAPH_NS == "" else "l2rwsr_default_nu15"
