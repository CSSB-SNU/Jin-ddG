"""Central configuration for the EGNN residue-wise ddG-class model.

Data is produced by the FoldX pipeline at /home/psh/FoldX and read by absolute
path. Model code/cache/runs live here under /home/psh/MetaLearning.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Roots
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
FOLDX = Path("/home/psh/FoldX")

GRAPH_DIR = FOLDX / "data" / "graph_residue"        # input interface graphs (<cid>.pt)
COMPLEX_DIR = FOLDX / "data" / "complexes"          # <cid>.pdb (label_seq numbering) + <cid>.json
DDG_TSV = FOLDX / "results" / "ddg_results.tsv"     # FoldX ALA-scan labels
DDG_SAT_TSV = FOLDX / "results" / "ddg_saturation.tsv"  # full saturation (all 20 AA)
CDR_CLUSTER = FOLDX / "data" / "cdr_cluster.tsv"    # complex_id -> cluster_rep (leakage control)
DMS_CSV = FOLDX / "data" / "dms_point_mutations.csv"
DMS_EXP_DIR = FOLDX / "data" / "dms_exp"

CACHE_DIR = HERE / "cache"
GRAPH_CACHE = CACHE_DIR / "graphs"                  # augmented graphs (coords+feat+label+mask)
DMS_GRAPH_CACHE = CACHE_DIR / "dms_graphs"          # expanded EVAL graphs for DMS complexes:
#   interface nodes (ab+ag) PLUS every DMS-scanned CDR residue, so the DMS eval can
#   cover all scanned residues (not just interface). Training still uses GRAPH_CACHE.
EXTRA_DIR = CACHE_DIR / "extra"                     # complexes built here (not in SAbDab/FoldX)
EXTRA_CIF = EXTRA_DIR / "cif"
SPLIT_JSON = CACHE_DIR / "split.json"
DMS_LABELS_JSON = CACHE_DIR / "dms_labels.json"
RUNS_DIR = HERE / "runs"

# --------------------------------------------------------------------------- #
# Graph-level dG head (jointly trained with the residue ddG head).
#   train label  : FoldX WT complex binding dG  (results/<cid>/foldx/wt_bind.json)
#   val   label  : real SAbDab affinity Kd (M)  (data/affinity_cluster_map.csv)
# Antigen 40% seq-id clustering (data/seqs/*) groups complexes into CV folds.
# --------------------------------------------------------------------------- #
AFFINITY_CLUSTER_MAP = FOLDX / "data" / "affinity_cluster_map.csv"  # cid,affinity_M,ag_cluster_seqid40,ab_cluster_cdr90,...
ANTIGEN_INDEX = FOLDX / "data" / "seqs" / "antigen_index.tsv"       # complex_id \t antigen_chain \t seq_hash
ANTIGEN40_CLUSTER = FOLDX / "data" / "seqs" / "antigen40_cluster.tsv"  # rep_hash \t member_hash (mmseqs 40%)
DG_TRAIN_META_JSON = CACHE_DIR / "dg_train_meta.json"             # {cid: {dg, ag_cluster, ab_cluster}}  FoldX WT dG + clusters
DG_VAL_AFFINITY_JSON = CACHE_DIR / "dg_val_affinity.json"          # {cid: {kd_M, ag_cluster, ab_cluster}}  experimental Kd + clusters
DMS_ANTIGEN_CLUSTER_JSON = CACHE_DIR / "dms_antigen_cluster.json"  # {cid: ag_cluster} for DMS complexes

# --------------------------------------------------------------------------- #
# Atom-level graph (hierarchical GatorAffinity-style tower). Atom node feature =
# element only. Companion caches mirror the residue graphs' EXACT node order, so
# atom_to_residue indexes straight into the residue graph it was built against.
# Two caches because train (GRAPH_CACHE) and eval (DMS_GRAPH_CACHE) have different
# node sets for the same cid.
# --------------------------------------------------------------------------- #
ATOM_GRAPH_CACHE = CACHE_DIR / "atom_graphs"          # aligned to GRAPH_CACHE (train)
ATOM_DMS_GRAPH_CACHE = CACHE_DIR / "atom_dms_graphs"  # aligned to DMS_GRAPH_CACHE (eval)
ATOM_GRAPH_VERSION = 1
ATOM_EDGE_CUTOFF = 5.0                                 # connect two atoms if dist < 5 A
ELEMENT_VOCAB = ["C", "N", "O", "S", "P", "X"]         # X = Se / metals / unknown
ELEMENT_TO_IDX = {e: i for i, e in enumerate(ELEMENT_VOCAB)}
N_ELEMENTS = len(ELEMENT_VOCAB)

# --------------------------------------------------------------------------- #
# ESM2 per-residue embeddings. cache/esm2/ holds chain-hash <sha16>.pt (Tensor[L,1280])
# + manifest.json {cid:{chain:{hash,length,label_seq}}} (built by build_esm2_embeddings.py).
# We precompute per-NODE features aligned to each residue graph into companion caches
# (mirrors the atom caches), so the model just reads esm_feat[N,1280].
# --------------------------------------------------------------------------- #
ESM_CACHE = CACHE_DIR / "esm2"
ESM_NODE_CACHE = CACHE_DIR / "esm_graphs"             # aligned to GRAPH_CACHE (train)
ESM_NODE_DMS_CACHE = CACHE_DIR / "esm_dms_graphs"     # aligned to DMS_GRAPH_CACHE (eval)
ESM_NODE_VERSION = 1
ESM_DIM = 1280                                         # esm2_t33_650M_UR50D

# --------------------------------------------------------------------------- #
# AbRank dG fine-tuning. Paired binding-affinity benchmark + protenix-predicted
# structures (see data_prep/build_abrank_graphs.py). complex_id = "complex_"+
# sha1(f"{ab_h_clean}|{ab_l_clean}|{ag_clean}")[:16]; shard = complex_id[8:10]
# (first 2 hex). cif chains: A=VH, B=VL, C+=antigen (all complexes have VH+VL).
# --------------------------------------------------------------------------- #
ABRANK_DIR = Path("/home/psh/ab_distillation/data/abrank")
ABRANK_BENCH_DIR = ABRANK_DIR / "Benchmarks"
ABRANK_DS_CSV = ABRANK_DIR / "AbRank_dataset_updated_v2_with_hashes.csv"  # TSV
ABRANK_PRED_ROOT = Path("/home/psh/ab_distillation/predictions/protenix_v1/abrank/full")
ABRANK_CIF_DIR = ABRANK_PRED_ROOT / "cif"
ABRANK_CONF_DIR = ABRANK_PRED_ROOT / "confidence"
ABRANK_GRAPH_CACHE = CACHE_DIR / "abrank_graphs"      # <complex_id>.pt interface graphs
ABRANK_ESM_NODE_CACHE = CACHE_DIR / "abrank_esm_graphs"  # per-node ESM2 feats aligned to abrank graphs
ABRANK_NAME2CID = CACHE_DIR / "abrank_name2cid.json"  # {"<Abname>\t<Agname>": complex_id}
ABRANK_BEST_SAMPLE = CACHE_DIR / "abrank_best_sample.json"  # {complex_id: best_sample_k}
ABRANK_N_SAMPLES = 5
# ESM2 per-chain embeddings (Dualis), keyed by the AbRank CSV *_seq_hash columns:
#   <ABRANK_ESM2_DIR>/{ab_heavy,ab_light,ag}/esm2/<hash>.pt = Tensor[L,1280] (cleaned seq)
ABRANK_ESM2_DIR = ABRANK_DIR / "embeddings"


def abrank_graph_path(cid: str) -> Path:
    return ABRANK_GRAPH_CACHE / f"{cid}.pt"


def abrank_esm_node_path(cid: str) -> Path:
    return ABRANK_ESM_NODE_CACHE / f"{cid}.pt"


def abrank_esm2_chain_path(kind: str, seq_hash: str) -> Path:
    return ABRANK_ESM2_DIR / kind / "esm2" / f"{seq_hash}.pt"


def abrank_cif_path(cid: str, k: int) -> Path:
    return ABRANK_CIF_DIR / cid[8:10] / f"{cid}_sample_{k}.cif"


def abrank_conf_path(cid: str, k: int) -> Path:
    return ABRANK_CONF_DIR / cid[8:10] / f"{cid}_sample_{k}.npz"

# --------------------------------------------------------------------------- #
# Label thresholds (ddG in kcal/mol). raw -1/0/+1 -> CE class 0/1/2.
#   ddG <  DDG_LO            -> stabilizing   (raw -1, class 0)
#   DDG_LO <= ddG < DDG_HI   -> neutral       (raw  0, class 1)
#   ddG >= DDG_HI            -> destabilizing (raw +1, class 2)
# --------------------------------------------------------------------------- #
DDG_LO = -0.85
DDG_HI = 0.85
N_CLASSES = 3
N_TARGETS = 20          # mutation axis = the 20 standard AAs (WT slot masked per residue)
IGNORE_INDEX = -100

# Experimental ddG from DMS: ddG = -RT * ln(relative_affinity); RT at 298 K.
RT = 0.593

CLASS_NAMES = ["stabilizing", "neutral", "destabilizing"]

# Complexes excluded from training due to an upstream FoldX scFv-detection bug:
# the antibody is a single scFv chain whose light domain is encoded as the
# lowercase of the heavy id (e.g. 'dD','lL','Ee'); it was NOT flagged scfv, so the
# builder wrote the SAME chain twice as two cleaned chains -> byte-identical
# duplicate coordinates -> coincident graph nodes (dist2==0). Found by the dist2==0
# scan over all graphs. Tiny (4/4968); dropped to keep training data clean.
EXCLUDE_CIDS = {"3h3b_dD_B", "4f9l_dD_A", "4yjz_lL_E", "9mgb_Ee_O"}


def ddg_to_class(ddg: float) -> int:
    """ddG (kcal/mol) -> CE class {0,1,2}."""
    if ddg < DDG_LO:
        return 0
    if ddg >= DDG_HI:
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


def dg_pair_min_gap(fold: float, in_log10kd: bool) -> float:
    """Minimum value gap for a `fold`-fold affinity difference.
    in_log10kd=True -> gap in log10(Kd) units (= log10 fold); else FoldX dG kcal/mol."""
    return _math.log10(fold) if in_log10kd else RT * _math.log(fold)


# --- dG_objective="classify": ordinal 3-class binning (the -1/0/1 categorization) ----
# FoldX WT dG (kcal/mol) for train, experimental Kd (M) for val; class 0=strong .. 2=weak.
DG_LO = -17.85          # FoldX WT binding dG (kcal/mol)
DG_HI = -12.66
AFF_LO_M = 0.9e-9       # 0.9 nM
AFF_HI_M = 12.0e-9      # 12 nM


def dg_class(dg: float) -> int:
    """FoldX WT binding dG (kcal/mol) -> ordinal class {0=strong,1=mid,2=weak}."""
    return 0 if dg < DG_LO else (2 if dg >= DG_HI else 1)


def aff_class(kd_M: float) -> int:
    """Experimental Kd (Molar) -> ordinal class {0=strong,1=mid,2=weak}."""
    return 0 if kd_M < AFF_LO_M else (2 if kd_M >= AFF_HI_M else 1)


# --------------------------------------------------------------------------- #
# Amino-acid vocabulary (index for nn.Embedding). 'X'/unknown -> 20.
# --------------------------------------------------------------------------- #
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ORDER)}
AA_X_IDX = 20
N_AA = 21

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def aa_to_idx(aa: str) -> int:
    return AA_TO_IDX.get(aa, AA_X_IDX)


# --------------------------------------------------------------------------- #
# DMS antibody -> PDB id (user-supplied). value None = no structure available.
# The directory name matches data/dms_exp/<dir>/ and the `antibody_dir` column
# of dms_point_mutations.csv. Trastuzumab+Pertuzumab share 6oge (two Fabs).
# --------------------------------------------------------------------------- #
DMS_PDB: dict[str, str | None] = {
    "ABC101_Trastuzumab": "6oge",   # not yet cached (build in step 8)
    "ABC102_Pertuzumab": "6oge",    # not yet cached
    "ABC103_Atezolizumab": "5xxy",
    "ABC106_Bevacizumab": "1bj1",
    "ABC108_Adalimumab": "3wd5",
    "ABC109_Durvalumab": "5xj4",
    "ABC110_Avelumab": "5grj",
    "ABC111_Ipilimumab": "5tru",    # not yet cached
    "ABC114_Ustekinumab": "3hmx",
    "ABC115_Infliximab": "4g3y",
    "ABC117_Pembrolizumab": "5ggs",
    "ABC120_anti-BCL2": None,       # no PDB found -> excluded
    "ABC121_Cetuximab": "1yy9",
    "ABC122_Panitumumab": "5sx4",
    "ABC123_Camrelizumab": "7cu5",
    "ABC124_Cemiplimab": "7wvm",
    "ABC125_Dostarlimab": "7wsl",
    "ABC130_Bamlanivimab": "7kmg",
    "ABC134_Tixagevimab": "7l7d",
    "ABC148_anti-IL2": "6ye3",
    "ABC149_anti-HIV-gp41": "3q1s",
    "ABC173_anti-GIPR": "6dkj",
    "Dupilumab": "6wgl",
}


# Antigen target per DMS antibody (biology). Used to keep antibodies against the
# same antigen on the SAME val/test side (avoid epitope leakage) and for reporting.
DMS_TARGET: dict[str, str] = {
    "ABC101_Trastuzumab": "HER2", "ABC102_Pertuzumab": "HER2",
    "ABC103_Atezolizumab": "PD-L1", "ABC109_Durvalumab": "PD-L1",
    "ABC110_Avelumab": "PD-L1",
    "ABC117_Pembrolizumab": "PD-1", "ABC123_Camrelizumab": "PD-1",
    "ABC124_Cemiplimab": "PD-1", "ABC125_Dostarlimab": "PD-1",
    "ABC121_Cetuximab": "EGFR", "ABC122_Panitumumab": "EGFR",
    "ABC108_Adalimumab": "TNF", "ABC115_Infliximab": "TNF",
    "ABC106_Bevacizumab": "VEGF", "ABC111_Ipilimumab": "CTLA4",
    "ABC114_Ustekinumab": "IL23", "ABC148_anti-IL2": "IL2",
    "ABC149_anti-HIV-gp41": "gp41", "ABC173_anti-GIPR": "GIPR",
    "ABC130_Bamlanivimab": "SARS2-RBD", "ABC134_Tixagevimab": "SARS2-RBD",
    "Dupilumab": "IL4R", "ABC120_anti-BCL2": "BCL2",
}


# Antibodies whose PDB is NOT in the SAbDab/FoldX cache and is built locally by
# data_prep/build_complex.py. Explicit complex_id (chain pairing) per antibody.
# 6oge holds BOTH Fabs (user: B,C,A = Pertuzumab ; D,E,A = Trastuzumab; A = HER2).
DMS_CID_OVERRIDE: dict[str, str] = {
    "ABC101_Trastuzumab": "6oge_DE_A",
    "ABC102_Pertuzumab": "6oge_BC_A",
    "ABC111_Ipilimumab": "5tru_HL_C",   # chains confirmed by build_complex --inspect
}


def dms_graph_path(cid: str) -> Path:
    """Graph used for DMS eval: the expanded one if built, else the interface graph."""
    p = DMS_GRAPH_CACHE / f"{cid}.pt"
    return p if p.exists() else GRAPH_CACHE / f"{cid}.pt"


def atom_graph_path(cid: str) -> Path:
    """Companion atom graph aligned to the TRAIN residue graph (GRAPH_CACHE)."""
    return ATOM_GRAPH_CACHE / f"{cid}.pt"


def atom_dms_graph_path(cid: str) -> Path:
    """Companion atom graph aligned to the DMS eval residue graph; falls back to the
    train-aligned atom cache when dms_graph_path itself fell back to GRAPH_CACHE."""
    p = ATOM_DMS_GRAPH_CACHE / f"{cid}.pt"
    if p.exists():
        return p
    return ATOM_GRAPH_CACHE / f"{cid}.pt"


def esm_node_path(cid: str) -> Path:
    """Companion per-node ESM features aligned to the TRAIN residue graph."""
    return ESM_NODE_CACHE / f"{cid}.pt"


def esm_node_dms_path(cid: str) -> Path:
    """Companion per-node ESM features aligned to the DMS eval residue graph; falls back
    to the train-aligned cache when dms_graph_path fell back to GRAPH_CACHE."""
    p = ESM_NODE_DMS_CACHE / f"{cid}.pt"
    if p.exists():
        return p
    return ESM_NODE_CACHE / f"{cid}.pt"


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
        if cid is not None and (GRAPH_CACHE / f"{cid}.pt").exists():
            out[ab] = cid
    return out


def ensure_extra_dirs() -> None:
    for d in (EXTRA_DIR, EXTRA_CIF):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Run configuration (YAML file + dataclasses + CLI overrides).
# Defaults reproduce the current alanine-only v3 behaviour.
# --------------------------------------------------------------------------- #
from dataclasses import asdict, dataclass, field, fields, is_dataclass  # noqa: E402

CONFIG_DIR = HERE / "configs"


@dataclass
class DataCfg:
    mutation_mode: str = "ala"          # {"ala","all"} -- which AA columns to use


@dataclass
class ModelCfg:
    dim: int = 128
    layers: int = 4
    edge_dim: int = 2
    update_coords: bool = True
    dropout: float = 0.1
    n_targets: int = N_TARGETS          # 20-AA mutation axis
    n_classes: int = N_CLASSES
    target_aware_head: bool = False
    # --- hierarchical atom tower (GatorAffinity-style); use_atom_graph=False -> plain EGNN ---
    use_atom_graph: bool = False        # True -> HierEGNN (atom GNN -> pool -> fuse -> residue GNN)
    d_atom: int = 64                    # atom-tower hidden dim
    atom_layers: int = 2                # # of atom message-passing layers
    atom_edge_dim: int = 2              # atom edge attr = [dist, is_inter]
    att_dim: int = 32                   # cross-attention key/query dim (atom_pool="attn")
    atom_pool: str = "attn"             # atom->residue pooling: {"attn","mean"}
    n_elements: int = N_ELEMENTS        # atom element vocab size
    # --- ESM2 per-residue embeddings added to the node init (additive, projected) ---
    use_esm: bool = False               # True -> add esm_proj(esm_feat[N,1280]) to node init
    esm_dim: int = ESM_DIM              # ESM2-650M = 1280
    # --- graph-level dG head (jointly trained with the residue ddG head) ---
    use_dg_head: bool = False           # True -> add attention-pooled graph-level dG 3-class head
    dg_pool: str = "attn"               # node->graph dG pooling: {"attn","sum","mean"}
    dg_att_dim: int = 64                # attention-pool hidden dim (dg_pool="attn")


@dataclass
class TrainCfg:
    epochs: int = 60
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 16
    loss: str = "emd"                   # {"emd","focal"}
    gamma: float = 2.0
    alpha: bool = True                  # inverse-freq class weights
    alpha_power: float = 1.0
    select_metric: str = "macro_f1"     # {macro_f1, acc, auroc_destab, mean_auroc}
    select_on: str = "val"              # checkpoint-selection set: {"val"(meta), "test"(held-out)}
    patience: int = 15
    num_workers: int = 4
    seed: int = 0
    max_graphs: int = 0
    # --- meta-learning example reweighting (Ren et al. 2018) ---
    use_metalearn: bool = False         # True -> reweight FoldX train samples by DMS-val loss
    meta_lr: float = 1e-3               # virtual SGD step size alpha (~ train.lr)
    meta_val_batch: int = 0             # 0 = full DMS set every step; >0 = sample K complexes
    meta_weight_unit: str = "complex"   # reweight granularity: {"complex","entry"}
    meta_holdout_n: int = 0             # >0: hold out K random DMS complexes as a leak-free test
    meta_n_folds: int = 0               # >0: K-fold CV over DMS complexes (overrides meta_holdout_n)
    meta_fold: int = 0                  # which fold index is the TEST set (0..meta_n_folds-1)
    meta_weight_mode: str = "l2rw"      # {"l2rw"=clamp(>=0)+L1 (Ren2018), "softmax"=soft, no hard 0s}
    meta_temp: float = 1.0              # softmax temperature on standardized -grad_eps (higher=softer)
    # --- graph-level dG head: SCALAR score trained by margin ranking (model.use_dg_head) ---
    dg_loss_weight: float = 1.0         # weight of the dG ranking pass (relative to ddG; LR-scaled)
    dg_margin: float = 1.0              # MarginRankingLoss margin (score-scale)
    dg_pair_min_fold: float = 10.0      # only pair samples >= this fold-difference in affinity (Kd)
    dg_intra_per_cluster: int = 10      # >0: also add intra-antigen-cluster pairs, <=K per antigen cluster (K=10 ~ 1:1 intra:inter on train); 0 = inter only
    dg_batch_pairs: int = 32            # pairs per dG-ranking batch (2x graphs)
    dg_match_rounds: int = 4            # re-draw rounds: pick 1 rep / (ab,ag) group, match, retry leftovers
    dg_max_pairs: int = 0               # >0: cap training pairs per epoch (speed)
    # --- antigen-cluster grouped K-fold CV (held-out test by antigen 40% seq-id) ---
    cv_folds: int = 0                   # >0: group DMS (ddG) and affinity (dG) eval sets into K antigen-clustered folds (0 = legacy no-holdout / random meta CV)
    cv_fold: int = 0                    # which fold index is the held-out TEST set (0..cv_folds-1)


@dataclass
class EvalCfg:
    split: str = "both"                 # {val, test, both}


@dataclass
class WandbCfg:
    enabled: bool = False
    project: str = "egnn-ddg-dms"
    mode: str = "online"                # {online, offline, disabled}


@dataclass
class DGCfg:
    """Graph-level dG head fine-tuning on AbRank paired affinity (margin ranking)."""
    init_ckpt: str = "runs/v5_all_best.pt"   # backbone init (no-metalearn EGNN)
    margin: float = 1.0                       # MarginRankingLoss margin (score scale)
    aux_huber_weight: float = 0.5             # weight of auxiliary Huber on (dG_a-dG_b) vs Delta_log(KD); 0 = pure ranking
    huber_delta: float = 1.0                  # Huber delta (log10-KD units) where it switches L2->L1
    lr: float = 1e-4                          # full fine-tune LR
    weight_decay: float = 1e-4
    epochs: int = 30
    batch_pairs: int = 16                     # pairs per batch (2x graphs)
    patience: int = 8
    pool: str = "attn"                        # node->graph dG pooling: {"attn","sum","mean"}
    att_dim: int = 64                         # attention-pool hidden dim (pool="attn")
    freeze_backbone: bool = False             # True -> no grad to v5 EGNN encoder (head-only)
    same_antigen_only: bool = False           # train only on same-antigen pairs (Agname1==Agname2)
    use_esm: bool = False                     # attach per-node ESM2 feats (use with an esmsm backbone)
    seed: int = 0
    num_workers: int = 4
    max_pairs: int = 0                        # >0: cap train pairs (smoke)


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    wandb: WandbCfg = field(default_factory=WandbCfg)
    dg: DGCfg = field(default_factory=DGCfg)


_ENUMS = {
    "data.mutation_mode": {"ala", "all"},
    "train.loss": {"emd", "focal"},
    "train.select_metric": {"macro_f1", "acc", "auroc_destab", "mean_auroc"},
    "train.meta_weight_unit": {"complex", "entry"},
    "train.meta_weight_mode": {"l2rw", "softmax"},
    "train.select_on": {"val", "test"},
    "model.atom_pool": {"attn", "mean"},
    "model.dg_pool": {"attn", "sum", "mean"},
    "dg.pool": {"attn", "sum", "mean"},
    "eval.split": {"val", "test", "both"},
    "wandb.mode": {"online", "offline", "disabled"},
}


def _build_section(cls, d: dict):
    valid = {f.name for f in fields(cls)}
    bad = set(d) - valid
    if bad:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(bad)}")
    return cls(**{k: d[k] for k in d})


def load_config(path=None) -> "Config":
    """Load a YAML config, deep-merged over dataclass defaults. None -> default.yaml."""
    import yaml
    p = Path(path) if path else (CONFIG_DIR / "default.yaml")
    raw = {}
    if p and Path(p).exists():
        raw = yaml.safe_load(Path(p).read_text()) or {}
    elif path:
        raise FileNotFoundError(f"config not found: {p}")
    cfg = Config(
        data=_build_section(DataCfg, raw.get("data", {})),
        model=_build_section(ModelCfg, raw.get("model", {})),
        train=_build_section(TrainCfg, raw.get("train", {})),
        eval=_build_section(EvalCfg, raw.get("eval", {})),
        wandb=_build_section(WandbCfg, raw.get("wandb", {})),
        dg=_build_section(DGCfg, raw.get("dg", {})),
    )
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
