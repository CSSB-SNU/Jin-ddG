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
    meta_method: str = "l2rw"           # {"l2rw"(Ren 2018), "mwnet"(Shu 2019 Meta-Weight-Net)}
    meta_wnet_hidden: int = 100         # MW-Net hidden units (1-layer MLP)
    meta_wnet_lr: float = 1e-3          # MW-Net (Theta) optimizer lr (beta)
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


@dataclass
class EvalCfg:
    split: str = "both"                 # {val, test, both}


@dataclass
class WandbCfg:
    enabled: bool = False
    project: str = "egnn-ddg-dms"
    mode: str = "online"                # {online, offline, disabled}


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    wandb: WandbCfg = field(default_factory=WandbCfg)


_ENUMS = {
    "data.mutation_mode": {"ala", "all"},
    "train.loss": {"emd", "focal"},
    "train.select_metric": {"macro_f1", "acc", "auroc_destab", "mean_auroc"},
    "train.meta_weight_unit": {"complex", "entry"},
    "train.select_on": {"val", "test"},
    "train.meta_method": {"l2rw", "mwnet"},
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
