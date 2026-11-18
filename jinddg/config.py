from __future__ import annotations

import glob
import os
from pathlib import Path


# ============================================================================
# COMMON
# Repo root, external roots, and the graph-cache namespace.
# ============================================================================

# REPOSITORY ROOT, one level above this file: config.py lives in jinddg/, but HERE anchors
# runs/, cache/ and configs/ at the repository root. `.parent` alone would point every one of
# them at jinddg/.
HERE = Path(__file__).resolve().parent.parent

CONFIG_DIR = HERE / "configs"        # the YAML config + data tables

def _local() -> dict:
    """configs/local.yaml if present: {name: absolute path} for this machine's data roots.

    Gitignored on purpose. The tracked package must carry NO absolute path (standing rule, user
    2026-08-31) -- a recipient's checkout is not at this checkout's location and none of these
    directories exist for them, so a baked-in default fails as a missing file mid-run rather than
    at import. Machine paths live here or in the environment; the package itself stays portable."""
    p = CONFIG_DIR / "local.yaml"
    if not p.exists():
        return {}
    import yaml
    return yaml.safe_load(p.read_text()) or {}


_LOCAL = _local()


def _ext(env: str, name: str) -> Path:
    """An EXTERNAL data root: `$<env>`, else configs/local.yaml's `name`, else <repo>/<name>.

    Deliberately does NOT check existence -- most consumers touch only one of these roots, and
    failing at import because an unrelated dataset is absent would make the package unusable for
    everything else."""
    return Path(os.environ.get(env) or _LOCAL.get(name) or (HERE / name))

# GRAPH namespace (MLGRAPH_NS). "" = original graphs; "_ctx6" = same target nodes plus a 6 A
# context shell (y=IGNORE, mask=0, so context feeds message passing but never the loss). Every
# graph cache below is suffixed with it; if_logits/mpnn_struct are not, being keyed by
# (chain, label_seq) over the full structure, so one copy serves both generations.
GRAPH_NS = os.environ.get("MLGRAPH_NS", "")

if GRAPH_NS not in ("", "_ctx6"):
    raise ValueError(f"MLGRAPH_NS must be '' or '_ctx6', got {GRAPH_NS!r}")
import math as _math
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass  # noqa: E402


# ============================================================================
# INPUT DATA
# Where the prepared inputs live. CACHE_DIR is the one path a new machine sets.
# ============================================================================

FOLDX = _ext("MLDDG_FOLDX", "foldx")

GRAPH_DIR = FOLDX / "data" / "graph_residue"        # input interface graphs (<cid>.pt)

COMPLEX_DIR = FOLDX / "data" / "complexes"          # <cid>.pdb (label_seq numbering) + <cid>.json

DDG_SAT_TSV = FOLDX / "results" / "ddg_saturation.tsv"  # full saturation (all 20 AA)

CDR_CLUSTER = FOLDX / "data" / "cdr_cluster.tsv"    # complex_id -> cluster_rep (leakage control)

DMS_CSV = FOLDX / "data" / "dms_point_mutations.csv"

DMS_EXP_DIR = FOLDX / "data" / "dms_exp"

# Every prepared input the model reads -- graphs, labels, IF logits, splits. THE one path a new
# machine sets, via $MLDDG_CACHE or configs/local.yaml; falls back to <repo>/cache so a fresh clone
# works with no environment at all.
CACHE_DIR = _ext("MLDDG_CACHE", "cache")

GRAPH_CACHE = CACHE_DIR / f"graphs{GRAPH_NS}"       # augmented graphs (coords+feat+label+mask)

REG_GRAPH_CACHE = CACHE_DIR / f"graphs_reg{GRAPH_NS}"   # FoldX train graphs, y = CONTINUOUS ΔΔG

DMS_GRAPH_CACHE = CACHE_DIR / f"dms_graphs{GRAPH_NS}"   # expanded EVAL graphs for DMS complexes:

DMS_REG_GRAPH_CACHE = CACHE_DIR / f"dms_graphs_reg{GRAPH_NS}"  # DMS graphs w/ CONTINUOUS ΔΔG y for

SPLIT_JSON = CACHE_DIR / "split.json"

DMS_LABELS_JSON = CACHE_DIR / "dms_labels.json"

# reg (regression) mode: DMS val labels carry continuous ΔΔG (measured only, non_binding
# dropped). FoldX train target is the continuous ΔΔG looked up from the saturation TSV at
# load time (no new cache).
REG_DMS_LABELS_JSON = CACHE_DIR / "dms_labels_reg.json"

DMS_ANTIGEN_CLUSTER_JSON = CACHE_DIR / "dms_antigen_cluster.json"  # {cid: ag_cluster} for DMS complexes

#   interface nodes (ab+ag) PLUS every DMS-scanned CDR residue, so the DMS eval can
#   cover all scanned residues (not just interface). Training still uses GRAPH_CACHE.
EXTRA_DIR = CACHE_DIR / "extra"                     # complexes built here (not in SAbDab/FoldX)

EXTRA_CIF = EXTRA_DIR / "cif"

# Per-cid full-complex backbone (X, mask, residue_idx, chain_enc, seq_map). Feeds the epsilon
# head and the ProteinMPNN pass; graph-order-agnostic, so one copy serves train and DMS-eval.
MPNN_STRUCT_CACHE = CACHE_DIR / "mpnn_struct"

# Pretrained soluble ProteinMPNN (k_neighbors=48, 0.20 train backbone noise). It produces the
# IF-logit node feature the default model depends on, and it is NOT part of this package -- it is a
# third-party repo + weights. The default location is the clone used on this machine; a deployed
# user points JINDDG_MPNN_REPO at their own clone instead. dataset.compute_if_logits loads it and
# raises with these paths named when it is absent.
def _find_mpnn_repo() -> "Path":
    """JINDDG_MPNN_REPO, else the first candidate that exists, else the README's location.

    `./ProteinMPNN` is what the README's clone step produces; the second candidate is a dev tree, which
    is not part of the distribution."""
    env = os.environ.get("JINDDG_MPNN_REPO", "")
    if env:
        return Path(env)
    for c in (HERE / "ProteinMPNN", HERE / "bench" / "repos" / "ProteinMPNN"):
        if c.is_dir():
            return c
    return HERE / "ProteinMPNN"

MPNN_REPO = _find_mpnn_repo()

MPNN_WEIGHTS = MPNN_REPO / "soluble_model_weights" / "v_48_020.pt"

def mpnn_struct_path(cid: str) -> "Path":
    return MPNN_STRUCT_CACHE / f"{cid}.pt"

# ProteinMPNN inverse-folding log P(aa|structure), bound and unbound, per (chain, label_seq).
# Column j == AA_ORDER[j]. Built by data.build_if_logits, or on demand by dataset.compute_if_logits.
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

# ============================================================================
# LABELS
# The ddG target axis: thresholds, the 20-AA mutation axis, and the bin layouts.
# ============================================================================

# The ddG target is CONTINUOUS: the head predicts a DISTRIBUTION over the bins of the active
# scheme (the `bins` table in model.yaml), and the loss bins the target on the fly.
N_TARGETS = 20          # mutation axis = the 20 standard AAs (WT slot masked per residue)

N_BINS = 15             # the shipped head's bin count; model.n_classes must match the ddg15 scheme

IGNORE_INDEX = -100

# Experimental ddG from DMS: ddG = -RT * ln(relative_affinity); RT at 298 K.
RT = 0.593

# Amino-acid vocabulary (index for nn.Embedding). 'X'/unknown -> 20.
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"

AA_TO_IDX = {a: i for i, a in enumerate(AA_ORDER)}

AA_X_IDX = 20

N_AA = 21

def aa_to_idx(aa: str) -> int:
    return AA_TO_IDX.get(aa, AA_X_IDX)

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Data tables: the `bins` block of configs/model.yaml, the `dms` block of configs/data.yaml.
# Fitted bin edges and the DMS roster -- data, not code. Loaded once at import; consumers still
# read C.DIST_BIN_SCHEMES / C.DMS_PDB.
# Data tables live INSIDE the config file of the domain they belong to -- the bin layouts in
# model.yaml, the DMS roster in data.yaml -- so there is one file per domain and no extra ones.
# load_config() pops these keys before validating, since they are tables rather than fields.
TABLE_KEYS = {"model": ("bins", "members"), "data": ("dms",), "train": ("member_epochs",)}


def _table(section: str, key: str) -> dict:
    import yaml
    p = CONFIG_DIR / f"{section}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing")
    if key not in TABLE_KEYS.get(section, ()):
        raise KeyError(f"{key!r} is not a table of {section}.yaml")
    raw = yaml.safe_load(p.read_text()) or {}
    if key not in raw:
        raise KeyError(f"{p} has no {key!r} block (it holds the {key} table)")
    return raw[key]

DIST_BIN_SCHEMES = _table("model", "bins")

# The released ensemble, split across the two files by domain: the encoders in model.yaml, the
# epochs they are taken at in train.yaml. Training selects nothing, so an epoch is a property of
# the release rather than of a run -- see the member_epochs block.
MEMBER_ARCH: dict = _table("model", "members")                 # member -> {dim, layers}
_EPOCHS = _table("train", "member_epochs")
MEMBER_EPOCHS: dict = _EPOCHS["single_mut"]                    # member -> {pretrain, finetune}
MULTI_MUT_EPOCH: int = int(_EPOCHS["multi_mut"]["finetune"])
DEFAULT_MEMBER = "d128L4"       # the one the multi-mutation path uses end to end

if set(MEMBER_ARCH) != set(MEMBER_EPOCHS):                     # one roster, two files
    raise ValueError(f"members disagree: model.yaml has {sorted(MEMBER_ARCH)}, "
                     f"train.yaml has {sorted(MEMBER_EPOCHS)}")


def member_epoch(member: str, stage: str = "finetune") -> int:
    """The epoch `member` is taken at, for "finetune" (the deployed checkpoint) or "pretrain" (the
    warm-start point stage 2 began from). Raises rather than guessing: an unrecorded epoch is one
    nobody selected, and the wrong epoch on the right weights is silent."""
    if member not in MEMBER_EPOCHS:
        raise KeyError(f"unknown member {member!r}; train.yaml defines {sorted(MEMBER_EPOCHS)}")
    rec = MEMBER_EPOCHS[member]
    if stage not in rec:
        raise KeyError(f"{member} has no {stage!r} epoch; recorded: {sorted(rec)}")
    return int(rec[stage])


def dist_bins(scheme: str, lo: float, hi: float, n_classes: int):
    """Return (edges, centers) for a distogram bin scheme: the NON-UNIFORM table in model.yaml,
    one entry per scheme. `lo`/`hi` are accepted (callers pass the configured ΔΔG range) but a
    named scheme carries its own edges, so they are not read.

    edges is a list of len n_classes+1 -> the loss takes the bucketize path. ΔΔG=0 is a hard edge
    in every shipped scheme, so no bin straddles it."""
    if scheme not in DIST_BIN_SCHEMES:
        raise KeyError(f"unknown bin_scheme {scheme!r}; model.yaml defines "
                       f"{sorted(DIST_BIN_SCHEMES)}")
    s = DIST_BIN_SCHEMES[scheme]
    assert len(s["edges"]) - 1 == n_classes == len(s["centers"]), \
        f"bin_scheme={scheme} has {len(s['edges'])-1} bins but n_classes={n_classes}"
    return list(s["edges"]), list(s["centers"])

# Upper bound (INCLUSIVE) on mutations per variant for multi-mutation training AND evaluation.
# One constant instead of the six scattered CLI defaults that previously disagreed -- the published
# artifacts were tagged `_nmut2to10` while the manuscript text said "2 <= n_mut <= 9".
MULTI_MAX_NMUT = 9


# ============================================================================
# DMS ROSTER
# Which antibodies exist, what they bind, which are excluded (`dms` block of configs/data.yaml).
# ============================================================================

_DMS = _table("data", "dms")

DMS_PDB: dict = _DMS["pdb"]                   # antibody dir -> PDB id (None = no structure)

DMS_TARGET: dict = _DMS["target"]             # antibody -> antigen (keeps same-antigen abs together)

DMS_CID_OVERRIDE: dict = _DMS["cid_override"]  # complexes built locally, not from the FoldX cache

EPISTASIS_AB_ORDER: list = _DMS["epistasis_ab_order"]   # fixed per-antibody panel order

EXCLUDE_CIDS = set(_DMS["exclude_cids"])           # FoldX scFv builder bug -> coincident nodes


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

def dms_reg_cids() -> list[str]:
    """Every DMS complex with a continuous-ΔΔG eval graph.

    The CV folds come from the CACHE, not from DMS_PDB: the cache is the ground truth for "which
    complexes actually have graphs". Four fold-construction sites share this one glob.
    """
    return sorted(p.stem for p in DMS_REG_GRAPH_CACHE.glob("*.pt"))

def ensure_extra_dirs() -> None:
    for d in (EXTRA_DIR, EXTRA_CIF):
        d.mkdir(parents=True, exist_ok=True)


# ============================================================================
# OUTPUTS
# Where training runs write. The figure/benchmark path helpers that used to live here drove the
# analysis tree, which is not part of this package.
# ============================================================================

RUNS_DIR = HERE / "runs"

def ensure_dirs() -> None:
    for d in (CACHE_DIR, GRAPH_CACHE, RUNS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ============================================================================
# RUN CONFIG
# The schema for configs/{data,model,train,eval,wandb}.yaml, and its loader.
# ============================================================================

@dataclass
class DataCfg:
    if_autobuild: bool
    dist_lo: float
    dist_hi: float
    label_source: str
    # Not a knob -- one scheme exists, so it is not in data.yaml. It stays a field because every
    # checkpoint records it and score.py refuses a checkpoint whose scheme it cannot resolve.
    bin_scheme: str = "ddg15"

@dataclass
class ModelCfg:
    dim: int
    layers: int
    edge_dim: int
    update_coords: bool
    dropout: float
    n_targets: int
    n_classes: int
    use_if: bool
    if_unbound: bool

@dataclass
class TrainCfg:
    epochs: int
    lr: float
    weight_decay: float
    batch_size: int
    save_epoch_ckpts: bool
    num_workers: int
    seed: int
    init_ckpt: str
    init_ckpt_partial: bool
    use_metalearn: bool
    meta_lr: float
    meta_val_batch: int
    meta_weight_unit: str
    cv_folds: int
    cv_fold: int
    leakfree_foldx: bool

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
    wandb: WandbCfg = field(default_factory=WandbCfg)

# Only fields with a real choice. data.bin_scheme is not here: one scheme exists, and dist_bins
# already raises on a name model.yaml does not define.
_ENUMS = {
    "data.label_source": {"foldx", "foldx+gp"},
    "train.meta_weight_unit": {"complex", "entry"},
    "wandb.mode": {"online", "offline", "disabled"},
}

_SECTIONS = {"data": "DataCfg", "model": "ModelCfg", "train": "TrainCfg",
             "wandb": "WandbCfg"}

def _build_section(cls, d: dict, where: str):
    """Construct one config section, requiring the YAML to supply every field that has no default.

    configs/<section>.yaml is the single place a tunable value lives, so a missing key is a real
    gap rather than something silently filled in from Python. The exception is a field with a
    dataclass default, which is one the YAML deliberately does not expose because there is nothing
    to choose -- data.bin_scheme is the only one. An unknown key is an error either way; that is
    what catches a setting left behind by a deleted arm."""
    valid = {f.name for f in fields(cls)}
    bad = sorted(set(d) - valid)
    if bad:
        raise ValueError(f"{where}: unknown {cls.__name__} keys {bad}")
    required = {f.name for f in fields(cls)
                if f.default is MISSING and f.default_factory is MISSING}
    missing = sorted(required - set(d))
    if missing:
        raise ValueError(f"{where}: missing {cls.__name__} keys {missing} -- every field without "
                         f"a default must be set there")
    return cls(**{k: d[k] for k in d})

def load_config(path=None) -> "Config":
    """Build the config from configs/{data,model,train,wandb}.yaml.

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
                f"{f} missing. The config lives in configs/{{data,model,train,wandb}}.yaml; "
                f"all four are required.")
        raw[sec] = _read(f)
        for _k in TABLE_KEYS.get(sec, ()):            # tables, not fields -- see TABLE_KEYS
            raw[sec].pop(_k, None)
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
