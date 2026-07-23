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

CACHE_DIR = Path("/public_data02/psh/affinity_cache")   # moved off /home (was HERE/"cache")
GRAPH_CACHE = CACHE_DIR / "graphs"                  # augmented graphs (coords+feat+label+mask)
DMS_REG_GRAPH_CACHE = CACHE_DIR / "dms_graphs_reg"  # DMS graphs w/ CONTINUOUS ΔΔG y (reg.json) for
                                                    # FINE-TUNING the dist/reg head ON DMS under CV
                                                    # (train_source=dms; build_dms_reg_labels.py)
DMS_GRAPH_CACHE = CACHE_DIR / "dms_graphs"          # expanded EVAL graphs for DMS complexes:
#   interface nodes (ab+ag) PLUS every DMS-scanned CDR residue, so the DMS eval can
#   cover all scanned residues (not just interface). Training still uses GRAPH_CACHE.
EXTRA_DIR = CACHE_DIR / "extra"                     # complexes built here (not in SAbDab/FoldX)
EXTRA_CIF = EXTRA_DIR / "cif"
SPLIT_JSON = CACHE_DIR / "split.json"
CDR_CLUSTER90_FOLDX = CACHE_DIR / "cdr_cluster90_foldx.tsv"  # complex_id->cluster_rep, CDR 90% (epoch sampling)
DMS_LABELS_JSON = CACHE_DIR / "dms_labels.json"
# SBE designed-antibody DMS sets (unseen targets) used as the held-out TEST when
# data.test_source=="sbe". Eval graphs + per-node ESM + labels are built by
# data_prep/build_sbe_eval_graphs.py (same schema as the DMS eval caches).
SBE_GRAPH_CACHE = CACHE_DIR / "sbe_graphs"          # interface eval graphs (build_from_cif)
SBE_ESM_NODE_CACHE = CACHE_DIR / "sbe_esm_graphs"   # per-node ESM2 aligned to SBE_GRAPH_CACHE
SBE_LABELS_JSON = CACHE_DIR / "sbe_labels.json"     # per-(node,target-AA) DMS labels
SBE_WORK_DIR = HERE / "tmp" / "sbe_work"            # raw structures + DMS csvs (user-provided)
# Binary (bin0) label caches: stabilizer = ΔΔG<0, destabilizer = ΔΔG>=0 (no neutral band).
# Separate dirs so the 3-class (ord3) caches above stay intact. Eval GRAPHS (dms_graphs,
# sbe_graphs) are reused as-is (y/mask are placeholders; labels come from these JSONs).
BIN_GRAPH_CACHE = CACHE_DIR / "graphs_bin"          # FoldX train graphs, y in {0,1}
BIN_DMS_LABELS_JSON = CACHE_DIR / "dms_labels_bin.json"
BIN_SBE_LABELS_JSON = CACHE_DIR / "sbe_labels_bin.json"
# ord3dms label caches: 3-class with DMS-scale cutoffs (0/1.0). FoldX train REUSES GRAPH_CACHE
# (kept at -0.85/0.85); only DMS val + SBE test labels are re-binned at the DMS scale.
ORD3DMS_DMS_LABELS_JSON = CACHE_DIR / "dms_labels_ord3dms.json"
ORD3DMS_SBE_LABELS_JSON = CACHE_DIR / "sbe_labels_ord3dms.json"
# reg (regression) mode: DMS val labels carry continuous ΔΔG (measured only, non_binding
# dropped). SBE test reuses SBE_LABELS_JSON (already has a continuous 'ddg'); FoldX train
# target is the continuous ΔΔG looked up from the saturation TSV at load time (no new cache).
REG_DMS_LABELS_JSON = CACHE_DIR / "dms_labels_reg.json"
REG_GRAPH_CACHE = CACHE_DIR / "graphs_reg"          # FoldX train graphs, y = CONTINUOUS ΔΔG
#   (float, baked once from the saturation TSV so reg training loads it directly -- no
#   per-__getitem__ ΔΔG lookup / per-worker saturation reload).
# ddgsrc single-mut fine-tune cache (train_source=dms+ddgsrc): DB ddg_sources SINGLES baked into the
# graphs_reg schema (structure copied from cache/ddg_sources/graphs, node order preserved). ddg-kind
# cells -> y/mask (distogram-CE); ranking-kind cells (apparent_kd/enrichment/proxy_ratio) -> rank_mask +
# binding, y = RT-converted proxy ΔΔG, mask=0 (CE never touches them; a within-complex ranking loss does).
DDGSRC_REG_GRAPH_CACHE = CACHE_DIR / "ddgsrc_graphs_reg"
# BA-DDG pseudo-label caches: same nodes/edges/mask as graphs_reg, but y = BA-DDG predicted
# ΔΔG (instead of FoldX). Lets the best model train on BA-DDG pseudo-labels (data.label_source
# = baddg) as a controlled FoldX-vs-BA-DDG swap. BADDG_SAT_CSV = the raw per-(cid,node,aa)
# BA-DDG predictions over graphs_reg's FoldX-labelled cells (built by bench.predict_ba
# --rows foldx_reg); BADDG_GRAPH_CACHE = those baked into graphs_reg-schema graphs.
BADDG_SAT_CSV = CACHE_DIR / "ba_ddg_foldx.csv"
BADDG_GRAPH_CACHE = CACHE_DIR / "graphs_baddg"
# UNSUPERVISED IF-derived TEACHER caches (graphs_reg schema; same node order + FoldX mask, y replaced with
# an RT-scaled ProteinMPNN / BA-cycle ΔΔG from the cached bound/unbound IF logits). For the 3-teacher mix
# (label_source=foldx+proteinmpnn+bacycle): each covers BOTH SAbDab and general_protein cids (data_prep/
# build_mpnn_bacycle_teachers.py). MPNN ΔΔG=-RT·Δlog P_bound; BA-cycle ΔΔG=-RT·(Δbound-Δunbound).
MPNN_TEACHER_CACHE = CACHE_DIR / "graphs_mpnn"
BACYCLE_TEACHER_CACHE = CACHE_DIR / "graphs_bacycle"
# Double-mutation FoldX labels for the DoubleMutModel pair head (egnn/double_mut.py,
# train_double_mut.py). FOLDX_DOUBLE_LABELS_JSONL = the FoldX-scored double-mutant binding ΔΔG
# over multimut_candidates (bench/foldx_multimut.py -> build_multimut_labels.py, n_mut==2 records;
# schema {cid, combo_id, n_mut, muts:[{node_idx,aa_idx,wt_idx,mt_aa}], ddg, src:"foldx_multi"}).
# DOUBLE_MUT_CACHE = those grouped per cid into sparse index tensors {idx_i,idx_j,aa_i,aa_j,wt_i,
# wt_j,ddg} (data_prep/build_double_mut_cache.py); node_idx indexes the graphs_reg node order, so
# the pair head gathers cells [i, j, aa_i*20+aa_j] directly.
FOLDX_DOUBLE_LABELS_JSONL = CACHE_DIR / "foldx_double_labels.jsonl"
DOUBLE_MUT_CACHE = CACHE_DIR / "double_mut_foldx"


def double_mut_path(cid: str) -> "Path":
    return DOUBLE_MUT_CACHE / f"{cid}.pt"


# FoldX TRIPLE (n_mut==3) pseudo-labels: foldx_multi_labels.jsonl holds {cid,combo_id,n_mut,muts:
# [{node_idx,aa_idx,wt_idx,mt_aa}],ddg,src} with node_idx already in graphs_reg node order (same as
# the double file). TRIPLE_MUT_CACHE = those grouped per cid into sparse tensors {nodes[T,3],aas[T,3],
# wts[T,3],ddg[T]} (data_prep/build_foldx_triple_cache.py) for the composed multi-mut training path.
FOLDX_MULTI_LABELS_JSONL = CACHE_DIR / "foldx_multi_labels.jsonl"
TRIPLE_MUT_CACHE = CACHE_DIR / "triple_mut_foldx"


def triple_mut_path(cid: str) -> "Path":
    return TRIPLE_MUT_CACHE / f"{cid}.pt"


# Prompt-DDG pseudo-label caches: IDENTICAL role to the BA-DDG ones above but the predictor is
# Prompt-DDG (lirongwu/prompt-ddg, microenvironment-aware prompt model). PROMPTDDG_SAT_CSV = raw
# per-(cid,node,aa) Prompt-DDG predictions over graphs_reg's FoldX cells (built by
# bench.predict_prompt_ddg --rows foldx_reg, sharded); PROMPTDDG_GRAPH_CACHE = those baked into
# graphs_reg-schema graphs (data.label_source=promptddg).
PROMPTDDG_SAT_CSV = CACHE_DIR / "prompt_ddg_foldx.csv"
PROMPTDDG_GRAPH_CACHE = CACHE_DIR / "graphs_promptddg"
# best-model (esm_reg 5-fold CV ENSEMBLE) ΔΔG pseudo-labels over the SAME FoldX cells:
# graphs_reg drop-in with y = mean grid prediction of the 5 esm_reg_cv folds (mask unchanged).
# A third reg TRAIN label source (data.label_source=modelpred) alongside foldx / baddg.
MODELPRED_GRAPH_CACHE = CACHE_DIR / "graphs_modelpred"
# Per-fold LEAK-FREE self-label caches: graphs_modelpred_f{n} = best-model fold_n's OWN grid
# predictions (NOT the 5-fold ensemble). Training modelpred fold_n on graphs_modelpred_f{n} never
# sees fold_n's held-out antigen DMS (fold_n excluded it from L2RW meta), so the self-distillation
# is fully leak-free. Selected by data.label_source=modelpred_self (fold-matched per cv_fold).


def modelpred_self_cache(fold) -> "Path":
    return CACHE_DIR / f"graphs_modelpred_f{int(fold)}"


# Per-fold LEAK-FREE Phase-I (DMS+SKEMPI distribution model) self-label caches: graphs_p1pred_f{n}
# = p1_dms_skempi fold_n's expected-ΔΔG predictions over the FoldX cells. fold_n never saw fold_n's
# held-out antigen DMS, so using it as a 4-way-mix pseudo-label source is leak-free per fold.
def p1pred_self_cache(fold) -> "Path":
    return CACHE_DIR / f"graphs_p1pred_f{int(fold)}"


# Per-fold LEAK-FREE SELF-DISTILLATION caches from the CURRENT DEFAULT model (l2rwsr_l3, nu15
# distogram, no-ESM+IF): graphs_selfdistill_f{n} = l2rwsr_l3 fold_n's expected-ΔΔG predictions
# over the FoldX cells (build_selfdistill_labels.py, teacher=ckpt/l2rwsr_l3_cv_f{n}/ep5). fold_n
# never saw fold_n's held-out antigen DMS, so training a fresh student on it and evaluating OOF on
# fold_n is leak-free per fold. Used by data.label_source=selfdistill (REPLACES FoldX; fold-matched
# per cv_fold) to test whether self-distilling the default's own predictions + L2RW beats FoldX.
def selfdistill_self_cache(fold) -> "Path":
    return CACHE_DIR / f"graphs_selfdistill_f{int(fold)}"


# Per-fold teacher-CONSENSUS caches (built by data_prep/build_teacher_consensus.py): the 4 teacher
# pseudo-labels {FoldX, BA-ddG, prompt-ddG, P1pred(fold)} scale-ALIGNED to a common ΔΔG frame and
# combined per cell into ONE target. kind: "mean" (equal-weight aligned mean), "gls" (reliability
# ρ²/(1-ρ²)-weighted aligned mean), "rawmean" (naive raw mean, no alignment). Each graph also carries
# a baked `disagreement [N,20]` = aligned-space per-cell teacher std (for Stage-2 uncertainty). Same
# nodes/edges/mask as graphs_reg (IF/eval attach unchanged). P1pred is per-fold so these are per-fold.
def consensus_cache(kind: str, fold) -> "Path":
    return CACHE_DIR / f"graphs_{kind}_f{int(fold)}"


# ProteinMPNN-encoder backbone (MPNNDist, egnn/mpnn.py): per-cid FULL-complex backbone structure
# parsed by data_prep/build_mpnn_struct.py (BA-DDG parse_biopython_structure) -> X[L,4,3]
# (N/CA/C/O), aa[L], residue_idx[L], chain_enc[L], mask[L], seq_map{(chain,label_seq):full_idx}.
# `node_to_full` is computed at load time from each graph's node_chain/node_label_seq, so ONE
# struct cache serves both train (graphs_reg) and DMS-eval graph node orders.
MPNN_STRUCT_CACHE = CACHE_DIR / "mpnn_struct"
# pretrained soluble ProteinMPNN encoder weights (k_neighbors=48, 0.20 train backbone noise);
# only the encoder subset (features/W_e/encoder_layers) is loaded into MPNNDist.
MPNN_WEIGHTS = HERE / "bench" / "repos" / "ProteinMPNN" / "soluble_model_weights" / "v_48_020.pt"


def mpnn_struct_path(cid: str) -> "Path":
    return MPNN_STRUCT_CACHE / f"{cid}.pt"


# ProteinMPNN inverse-folding per-residue log-probs (data_prep/build_if_logits.py): the FULL
# ProteinMPNN (encoder+decoder, soluble v_48_020) `unconditional_probs` -> structure-only
# log P(aa | structure) over the 20 standard AAs (column j == log P(AA_ORDER[j])).
#   bound[L,20]   : whole complex (partner-chain context included)
#   unbound[L,20] : each chain run isolated (bound coords reused, partners removed from kNN; NO
#                   refolding). ΔLLR(bound-unbound) isolates the binding contribution.
# Leak-free fixed featurizer (no labels) -> built once, shared across all CV folds (like ESM2).
# Stores seq_map (same as mpnn_struct) so dataset.attach_if maps graph nodes -> full rows.
IF_LOGITS_CACHE = CACHE_DIR / "if_logits"


def if_logits_path(cid: str) -> "Path":
    return IF_LOGITS_CACHE / f"{cid}.pt"


# BA-cycle ddG input-FEATURE cache: IDENTICAL role to if_logits above, but the per-residue signal is
# the BA-cycle (aim-uofa/BA-DDG, --mode ba_cycle) UNSUPERVISED thermodynamic-cycle ΔΔG over the 20 AAs
# (a [L,20] grid: ddg[res, mt] = ΔΔG of mutating res's WT -> AA_ORDER[mt]; WT column / unscored = 0).
# Computed over ALL nodes of the SAbDab (graphs_reg) + DMS (dms_graphs) cached graphs by
# bench.predict_ba --mode ba_cycle --rows {foldx_all,dms_all} (CSV shards), then baked into a per-cid
# graph-order-agnostic cache by data_prep/build_bacycle_feat.py. Stores seq_map{(chain,label_seq):row}
# so dataset.attach_bacycle maps graph nodes -> rows (same mechanism as attach_if). Leak-free (no
# labels) -> built ONCE, shared across all CV folds. Used via model.use_bacycle (input feature).
BACYCLE_CACHE = CACHE_DIR / "bacycle"


def bacycle_path(cid: str) -> "Path":
    return BACYCLE_CACHE / f"{cid}.pt"


# RDE-Network (luost26/RDE-PPI) pseudo-label caches: cache/graphs_reg drop-ins whose y = RDE-Network
# ΔΔG over both partners (antibody-side + antigen-side merged; built by data_prep/build_rde_labels.py
# from cache/rde_foldx*.csv shards). SKEMPI variant = saturation RDE labels on the leak-free SKEMPI
# graphs. RDE only mutates the "ligand" partner, so both-sides coverage = a default pass + a --swap
# pass merged. Another pseudo-label source for the mix (label_source=...+rde).
RDE_GRAPH_CACHE = CACHE_DIR / "graphs_rde"
RDE_SKEMPI_GRAPH_CACHE = CACHE_DIR / "skempi" / "graphs_rde"   # = SKEMPI_DIR/graphs_rde (defined later)


# general_protein: 41k FoldX-saturation general protein-protein dimers (same interface binding-ΔΔG
# format as SAbDab FoldX). Inputs (graph_residue/<cid>.pt skeletons, complexes/<cid>.{pdb,json}
# residue_map, ddg_saturation.tsv) are already in cache/general_protein. Build into DEDICATED gp
# caches so the SAbDab caches stay untouched; trained as a UNION via data.label_source=foldx+gp.
GENERAL_PROTEIN_DIR = CACHE_DIR / "general_protein"
GP_GRAPH_DIR = GENERAL_PROTEIN_DIR / "graph_residue"   # input interface skeletons (exist)
GP_COMPLEX_DIR = GENERAL_PROTEIN_DIR / "complexes"     # <cid>.pdb + <cid>.json residue_map (exist)
GP_DDG_SAT_TSV = GENERAL_PROTEIN_DIR / "ddg_saturation.tsv"  # continuous ΔΔG (exists)
GP_GRAPH_CACHE = GENERAL_PROTEIN_DIR / "graphs"        # prepared graphs (to build)
GP_REG_GRAPH_CACHE = GENERAL_PROTEIN_DIR / "graphs_reg"  # continuous-ΔΔG train graphs (to build)
GP_ESM_CACHE = GENERAL_PROTEIN_DIR / "esm2"            # chain-hash ESM store + manifest.json
GP_ESM_NODE_CACHE = GENERAL_PROTEIN_DIR / "esm_graphs"  # per-node ESM aligned to GP_GRAPH_CACHE


def gp_esm_node_path(cid: str) -> "Path":
    return GP_ESM_NODE_CACHE / f"{cid}.pt"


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
DDGSRC_DMS_EXCLUDE_JSON = CACHE_DIR / "ddgsrc_dms_exclude.json"    # {leak: {ddg_sources_cid: [DMS antigen names]}} 40% mmseqs DMS-antigen vs ddg_sources-antigen leak map (build_ddgsrc_dms_exclude.py)
# iAlign+seqid DB->held-out leak map (build_ialign_clusters.py): a DB cid leaks a DMS antigen iff
# iAlign interface IS-score>=0.3 (ab=1chain, ag=1chain) AND antigen seq-id>=40% (epitope-aware). SAME
# schema as DDGSRC_DMS_EXCLUDE_JSON so the trainer swaps in one line. DMS split stays mmseqs (unchanged).
IALIGN_HOME = Path("/home/psh/tools/ialign")                      # iAlign install (Perl driver + IS-align)
IFACE_PDB_CACHE = CACHE_DIR / "iface_pdb"                         # <cid>.pdb merged 2-chain (ab='A', ag='B')
IALIGN_SCORES_TSV = CACHE_DIR / "ialign_scores.tsv"              # cached pairwise IS-scores (DB x DMS)
IALIGN_DMS_EXCLUDE_JSON = CACHE_DIR / "ddgsrc_dms_exclude_ialign.json"   # {leak: {ddg_sources_cid: [DMS names]}}
                                                                 # ACTUAL builder output (build_ddgsrc_dms_exclude_ialign.py);
                                                                 # epitope-aware seqid>=40% AND IS-score>=0.3. Preferred over
                                                                 # the mmseqs-only DDGSRC_DMS_EXCLUDE_JSON when present.
DDGSRC_INTERACTIONS_JSON = CACHE_DIR / "ddgsrc_interactions.json" # {ddg_sources_cid: interaction} (abag/ppi/tcr_pmhc) for the
                                                                 # data.ddgsrc_interactions=abag_tcr TRAIN filter (build_ddgsrc_reg_labels.py)
IS_SCORE_THRESHOLD = 0.3
ANTIGEN_SEQID_MIN = 0.4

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

# Per-node TORSION-ANGLE features (build_torsion_node_feats.py): sin/cos of backbone
# phi/psi/omega + sidechain chi1..chi4 = 14 dims; undefined angles (chain termini / absent
# chi) -> (sin,cos)=(0,0). Two caches aligned to the train and DMS-eval residue graphs.
TORSION_NODE_CACHE = CACHE_DIR / "torsion_graphs"      # aligned to GRAPH_CACHE (train)
TORSION_NODE_DMS_CACHE = CACHE_DIR / "torsion_dms_graphs"  # aligned to DMS_GRAPH_CACHE (eval)
TORSION_NODE_VERSION = 1
TORSION_DIM = 14                                       # [sin,cos] x (phi,psi,omega,chi1..chi4)

# Per-node BIOPHYSICAL features (build_bpf_node_feats.py): structure-derived per-residue context,
# aligned to each residue graph's node order (SAME join contract as torsion/ESM: row j <-> node j).
# ONE 16-channel cache is baked once (leak-free, no labels); model.bpf_groups slices the active
# columns per experiment arm. Channels (fixed order = BPF_CHANNELS; each pre-normalised to ~O(1)):
#   0-2  SASA/burial : rSASA in complex, rSASA isolated-side, dSASA_rel (fraction buried on binding)
#   3-7  contacts    : cross-side heavy-atom contact counts (total<5A, hbond N/O<3.5A, salt<4A,
#                      hydrophobic C-C<4.5A) + is_interface flag
#   8-10 P-SEA SSE   : 3-state secondary-structure one-hot [helix, sheet, coil] (Cα geometry)
#   11-12 packing    : Cβ neighbour count (<10A), weighted contact number Σ1/d²
#   13-15 physchem   : WT residue formal charge, Kyte-Doolittle hydropathy, residue volume
# Two companion caches (train and DMS-eval residue graphs differ per cid), like torsion.
BPF_NODE_CACHE = CACHE_DIR / "bpf_graphs"              # aligned to GRAPH_CACHE (train)
BPF_NODE_DMS_CACHE = CACHE_DIR / "bpf_dms_graphs"      # aligned to DMS_GRAPH_CACHE (eval)
BPF_NODE_VERSION = 1
BPF_CHANNELS = [
    "rsasa_complex", "rsasa_unbound", "dsasa_rel",
    "n_contact_total", "n_contact_hbond", "n_contact_salt", "n_contact_hphob", "is_interface",
    "sse_helix", "sse_sheet", "sse_coil",
    "packing_cb", "packing_wcn",
    "phys_charge", "phys_hydropathy", "phys_volume",
]
BPF_DIM = len(BPF_CHANNELS)                            # 16
# group name -> channel indices. "all"/"geom"/"phys" are the 3-arm split; the finer groups
# (sasa/contacts/sse/packing) enable optional leave-one-in attribution arms.
BPF_GROUP_CHANNELS = {
    "all":      list(range(BPF_DIM)),
    "geom":     list(range(0, 13)),                   # SASA + contacts + SSE + packing (structural context)
    "phys":     [13, 14, 15],                         # WT charge/hydropathy/volume (aa-identity physchem)
    "sasa":     [0, 1, 2],
    "contacts": [3, 4, 5, 6, 7],
    "sse":      [8, 9, 10],
    "packing":  [11, 12],
}


def bpf_select_cols(groups: str) -> list[int]:
    """Resolve a bpf_groups spec ('all', 'geom', 'phys', or a '+'-joined set like 'sasa+packing')
    to a sorted unique list of channel indices into BPF_CHANNELS."""
    cols: set[int] = set()
    for g in str(groups).split("+"):
        g = g.strip()
        if not g:
            continue
        if g not in BPF_GROUP_CHANNELS:
            raise ValueError(f"unknown bpf group '{g}'; known: {sorted(BPF_GROUP_CHANNELS)}")
        cols.update(BPF_GROUP_CHANNELS[g])
    if not cols:
        raise ValueError(f"bpf_groups={groups!r} selected no channels")
    return sorted(cols)

# --------------------------------------------------------------------------- #
# SKEMPI v2 fine-tuning. Train graphs are built per chain-resolved #Pdb complex
# (two partners -> side 0/1), interface nodes PLUS every SKEMPI-mutated residue.
# Single-point ddG (= RT*ln(Aff_mut/Aff_wt)) -> 3-class labels in the SAME [N,20]
# y/mask grid as FoldX (consumed by the existing head + masked_emd_loss). DMS stays
# val/eval; DMS complexes whose antigen is >=40% seq-id to a SKEMPI antigen are
# dropped from val (leak control). The SKEMPI PDBs are RDE-cleaned, so mutations are
# mapped via the `Mutation(s)_cleaned` column (matches the PDB author numbering).
# --------------------------------------------------------------------------- #
SKEMPI_CSV = Path("/home/psh/skempi_v2.csv")                       # ';'-delimited
SKEMPI_PDB_DIR = Path("/home/psh/skempi_overlap_check/PDBs")       # <PDBID>.pdb (cleaned)
SKEMPI_DIR = CACHE_DIR / "skempi"
SKEMPI_GRAPH_CACHE = SKEMPI_DIR / "graphs"            # <#Pdb>.pt train graphs (FoldX-graph schema)
SKEMPI_REG_GRAPH_CACHE = SKEMPI_DIR / "graphs_reg"    # leak-free SKEMPI graphs w/ CONTINUOUS ΔΔG y
                                                      # (build_skempi_reg_labels.py) -> finetune dist/reg
                                                      # head on SKEMPI (train_source=skempi + cont mode)
SKEMPI_EXTRA_DIR = SKEMPI_DIR / "extra"               # <#Pdb>.json residue_map (for ESM manifest)
SKEMPI_ESM_NODE_CACHE = SKEMPI_DIR / "esm_graphs"     # per-node ESM feats aligned to SKEMPI graphs
SKEMPI_ESM_MANIFEST = SKEMPI_DIR / "esm2_manifest.json"   # {cid:{chain:{hash,length,label_seq}}}
SKEMPI_MANIFEST = SKEMPI_DIR / "manifest.txt"         # kept #Pdb cids, one per line
SKEMPI_DMS_EXCLUDE_JSON = SKEMPI_DIR / "dms_exclude.json"  # DMS cids to drop from val (40% leak)
# L2RW meta-val pools (build_skempi_metaval.py): full leak-free pool (all PPI types) and
# the antibody-antigen subset (Hold_out_type contains 'AB/AG') used by meta_val_source=dms+skempi
SKEMPI_METAVAL_LABELS = SKEMPI_DIR / "metaval_labels.json"
SKEMPI_METAVAL_MANIFEST = SKEMPI_DIR / "metaval_manifest.txt"
SKEMPI_METAVAL_ABAG_LABELS = SKEMPI_DIR / "metaval_abag_labels.json"
SKEMPI_METAVAL_ABAG_MANIFEST = SKEMPI_DIR / "metaval_abag_manifest.txt"
# overlap-check assets (mmseqs easy-cluster --min-seq-id 0.4 of DMS ∪ SKEMPI antigens)
SKEMPI_OVERLAP_DIR = Path("/home/psh/skempi_overlap_check")
SKEMPI_CLUSTER_TSV = SKEMPI_OVERLAP_DIR / "clust_out_cluster.tsv"  # rep<TAB>member
SKEMPI_DMS_IDS_TXT = SKEMPI_OVERLAP_DIR / "dms_ids.txt"            # "ANTIGEN|pdb_chain" per DMS antibody


def skempi_graph_path(cid: str) -> Path:
    return SKEMPI_GRAPH_CACHE / f"{cid}.pt"


def skempi_esm_node_path(cid: str) -> Path:
    return SKEMPI_ESM_NODE_CACHE / f"{cid}.pt"

# --------------------------------------------------------------------------- #
# Antibody PLM per-residue embeddings of the VARIABLE DOMAIN of every antibody
# chain (heavy/light, incl. nanobody single-H and scFv split into VH+VL). Built in
# two stages (data_prep/annotate_ab_domains.py -> data_prep/build_ab_plm_embeddings.py):
#   1) ANARCI -> cache/ab_domains.json : per-cid antibody units {heavy,light?} with
#      the V-domain span (seq + structure label_seq, row-aligned), chain type H/K/L.
#   2) 5 PLMs -> cache/ab_plm/<model>/<sha16>.pt (Tensor[L_vdom, D]) + manifest.json
#      {cid:{"units":[{heavy:{hash,length,label_seq,chain,type}, light:{...}|null}]}}.
# Paired-capable models (ablang2/igbert/igt5) embed heavy+light together (cross-chain
# context) and store per-chain rows; antiberty/ablang1 embed each chain alone.
# Join contract identical to ESM2: row i <-> chain label_seq[i] <-> graph node.
# --------------------------------------------------------------------------- #
AB_DOMAINS_JSON = CACHE_DIR / "ab_domains.json"
AB_PLM_CACHE = CACHE_DIR / "ab_plm"                    # <model>/<sha16>.pt + manifest.json
AB_PLM_DIM = {"antiberty": 512, "ablang1": 768, "ablang2": 480, "igbert": 1024, "igt5": 1024}


def ab_plm_chain_path(model: str, sha16: str) -> Path:
    return AB_PLM_CACHE / model / f"{sha16}.pt"


def ab_plm_manifest_path(model: str) -> Path:
    return AB_PLM_CACHE / model / "manifest.json"


# Per-NODE antibody-PLM features aligned to each residue graph (analogous to the ESM2
# node cache). Antibody VARIABLE-DOMAIN nodes carry the ab-PLM embedding; all other
# nodes (antigen + antibody constant domain) fall back to ESM2 (attached separately).
# Each file: {ab_feat[N, D_model], ab_mask[N] bool, num_nodes, ...}. One subtree per model;
# train graphs (GRAPH_CACHE) and DMS eval graphs (DMS_GRAPH_CACHE) have different node sets.
AB_PLM_NODE_CACHE = CACHE_DIR / "ab_plm_node"          # <model>/{train,dms}/<cid>.pt
AB_PLM_NODE_VERSION = 1


def ab_plm_node_path(model: str, cid: str, dms: bool) -> Path:
    sub = "dms" if dms else "train"
    return AB_PLM_NODE_CACHE / model / sub / f"{cid}.pt"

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
# DMS/SBE-scale 3-class cutoffs (ord3dms mode): DMS ΔΔG is on a different scale than FoldX,
# so DMS/SBE labels use these (stab<0, neutral [0,1), destab>=1) while FoldX keeps DDG_LO/HI.
DDG_LO_DMS = 0.0
DDG_HI_DMS = 1.0
N_CLASSES = 3
N_TARGETS = 20          # mutation axis = the 20 standard AAs (WT slot masked per residue)
IGNORE_INDEX = -100

# Experimental ddG from DMS: ddG = -RT * ln(relative_affinity); RT at 298 K.
RT = 0.593

CLASS_NAMES = ["stabilizing", "neutral", "destabilizing"]
CLASS_NAMES_BIN = ["stabilizing", "destabilizing"]   # bin0 mode: threshold at ddG=0


def class_names(n_classes: int) -> list[str]:
    """Class-name list for the active label mode (3 = ordinal band, 2 = binary at 0)."""
    return CLASS_NAMES_BIN if n_classes == 2 else CLASS_NAMES

# Complexes excluded from training due to an upstream FoldX scFv-detection bug:
# the antibody is a single scFv chain whose light domain is encoded as the
# lowercase of the heavy id (e.g. 'dD','lL','Ee'); it was NOT flagged scfv, so the
# builder wrote the SAME chain twice as two cleaned chains -> byte-identical
# duplicate coordinates -> coincident graph nodes (dist2==0). Found by the dist2==0
# scan over all graphs. Tiny (4/4968); dropped to keep training data clean.
EXCLUDE_CIDS = {"3h3b_dD_B", "4f9l_dD_A", "4yjz_lL_E", "9mgb_Ee_O"}


def ddg_to_class(ddg: float, binary: bool = False,
                 lo: float | None = None, hi: float | None = None) -> int:
    """ddG (kcal/mol) -> class. Default ordinal 3-band {stab0/neutral1/destab2} at
    DDG_LO/DDG_HI. binary=True (bin0 mode): no neutral, threshold at 0 -> 0 if ddG<0 else 1.
    lo/hi override the 3-class cutoffs (ord3dms mode uses DDG_LO_DMS/DDG_HI_DMS so DMS/SBE
    labels sit on their own scale while FoldX keeps DDG_LO/DDG_HI)."""
    if binary:
        return 0 if ddg < 0 else 1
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

# ---------------------------------------------------------------------------------------------
# NON-UNIFORM distogram bin schemes (data.bin_scheme). Built by analysis/scratch_bin_schemes.py as
# EQUAL-FREQUENCY bins over the pooled DMS+SKEMPI experimental single-point ΔΔG, with 0 forced as a
# hard edge (ΔΔG<0 and ΔΔG>=0 never share a bin). Fixes the class imbalance that starves the rare
# stabilizing bins under a uniform grid. `centers` = per-bin MEAN ΔΔG (not midpoint) -> unbiased
# E[ΔΔG] and tail-mass thresholds on wide/uneven bins. n_classes must equal len(edges)-1.
#   nu24 : 5 wide stab bins + 19 destab bins, ~600 samples each (balanced)
#   nu15 : same 5 stab bins + 10 destab bins (the 19 destab merged to 10; stab kept fine-grained)
DIST_BIN_SCHEMES = {
    "nu24": {
        "edges": [-6.0000, -0.5519, -0.2713, -0.1369, -0.0625, 0.0000, 0.0474, 0.1043, 0.1704,
                  0.2371, 0.3146, 0.4048, 0.5086, 0.6352, 0.7761, 0.9432, 1.1224, 1.3124, 1.5110,
                  1.7612, 2.0265, 2.3327, 2.7329, 3.3262, 8.0000],
        "centers": [-1.3392, -0.3901, -0.1962, -0.0981, -0.0313, 0.0187, 0.0754, 0.1353, 0.2010,
                    0.2748, 0.3581, 0.4555, 0.5702, 0.7009, 0.8590, 1.0328, 1.2172, 1.4114, 1.6325,
                    1.8903, 2.1758, 2.5363, 2.9951, 4.4535],
    },
    "nu15": {
        "edges": [-6.0000, -0.5519, -0.2713, -0.1369, -0.0625, 0.0000, 0.0985, 0.2204, 0.3771,
                  0.5783, 0.8594, 1.2036, 1.5790, 2.0849, 2.7734, 8.0000],
        "centers": [-1.3392, -0.3901, -0.1962, -0.0981, -0.0313, 0.0443, 0.1586, 0.2957, 0.4738,
                    0.7119, 1.0248, 1.3830, 1.8268, 2.4077, 3.7751],
    },
    # dnu15: DOUBLE-mutation bin scheme (analysis/build_dnu15.py). Equal-FREQUENCY within each side of
    # 0 (hard edge) over the probe DMS double-mutant ΔΔG: 5 bins <0 + 10 bins >=0 (#>=0 = 2x #<0).
    # Used by the DoubleMutModel's DOUBLE head only (the single head keeps nu15). Better-calibrated /
    # balanced bins for the wider, destab-skewed double distribution; 2 bins have center<-0.5.
    "dnu15": {
        "edges": [-6.0000, -0.7097, -0.4694, -0.2430, -0.1060, 0.0000, 0.1736, 0.3279, 0.5039,
                  0.7024, 0.9370, 1.1666, 1.4697, 1.8544, 2.3535, 8.0000],
        "centers": [-1.5116, -0.5972, -0.3613, -0.1698, -0.0537, 0.0878, 0.2542, 0.4181, 0.6019,
                    0.8232, 1.0465, 1.3106, 1.6550, 2.0746, 2.9530],
    },
    # mnu20: MULTI-mutation bin scheme (analysis/build_mnu20.py) for the attention set-head. Equal-
    # FREQUENCY within each side of 0 (hard edge) over ALL DMS multi (n>=2) ΔΔG: 8 bins <0 (stab,
    # emphasized) + 12 bins >=0 (destab). Outer edges [-8,12] capture the multi tails (range -5..+6.5).
    "mnu20": {
        "edges": [-8.0000, -1.1792, -0.8028, -0.5841, -0.4250, -0.3001, -0.1802, -0.0862, 0.0000,
                  0.1561, 0.3058, 0.4612, 0.6165, 0.7878, 0.9750, 1.1867, 1.4388, 1.7476, 2.1467,
                  2.7429, 12.0000],
        "centers": [-1.8457, -0.9705, -0.6858, -0.5033, -0.3605, -0.2379, -0.1315, -0.0413, 0.0773,
                    0.2325, 0.3823, 0.5384, 0.7014, 0.8809, 1.0781, 1.3070, 1.5847, 1.9379, 2.4225,
                    3.3983],
    },
    # rnu15: RESIDUAL bin scheme for the PairformerEpi distogram ε-head (analysis/build_rnu15.py).
    # Bins the epistasis RESIDUAL r = exp_ΔΔG − Σs (frozen l2rwsr_l3 additive) over the leak-clean DMS
    # DOUBLE residuals. MASS-WEIGHTED equal-frequency (each bin ~same # of double samples; NOT 5/10 --
    # residuals are neg-skewed 79%): 12 bins <0 + 3 bins >=0, 0.0 a HARD edge. centers = per-bin MEAN
    # residual. Used by the epi head's residual distogram CE; composition = Σs + E[residual] (scalar).
    "rnu15": {
        "edges": [-6.0000, -2.5454, -2.0190, -1.6728, -1.4228, -1.1685, -0.9452, -0.7736, -0.6134,
                  -0.4485, -0.2975, -0.1526, 0.0000, 0.2445, 0.7201, 8.0000],
        "centers": [-3.2737, -2.2477, -1.8428, -1.5492, -1.2852, -1.0420, -0.8621, -0.6937, -0.5333,
                    -0.3724, -0.2244, -0.0803, 0.1143, 0.4785, 1.3080],
    },
}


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

# Canonical antibody order for epistasis per-antibody 3x3 figures. FIXED placement (grouped by
# antigen target) so every epistasis plot puts the same antibody in the same grid cell; antibodies
# absent from a given dataset leave their cell empty rather than reflowing. Keep this list stable.
EPISTASIS_AB_ORDER: list[str] = [
    "ABC111_Ipilimumab",    "ABC173_anti-GIPR",     "ABC101_Trastuzumab",     # CTLA4 | GIPR | HER2
    "ABC102_Pertuzumab",    "ABC117_Pembrolizumab", "ABC110_Avelumab",        # HER2  | PD-1 | PD-L1
    "ABC130_Bamlanivimab",  "ABC108_Adalimumab",    "ABC149_anti-HIV-gp41",   # SARS2 | TNF  | gp41
]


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


def sbe_graph_path(cid: str) -> Path:
    """SBE designed-antibody eval graph (built by data_prep/build_sbe_eval_graphs.py)."""
    return SBE_GRAPH_CACHE / f"{cid}.pt"


def sbe_esm_node_path(cid: str) -> Path:
    """Companion per-node ESM features aligned to the SBE eval residue graph."""
    return SBE_ESM_NODE_CACHE / f"{cid}.pt"


def torsion_node_path(cid: str) -> Path:
    """Companion per-node torsion features aligned to the TRAIN residue graph."""
    return TORSION_NODE_CACHE / f"{cid}.pt"


def torsion_node_dms_path(cid: str) -> Path:
    """Companion per-node torsion features aligned to the DMS eval residue graph; falls
    back to the train-aligned cache when dms_graph_path fell back to GRAPH_CACHE."""
    p = TORSION_NODE_DMS_CACHE / f"{cid}.pt"
    if p.exists():
        return p
    return TORSION_NODE_CACHE / f"{cid}.pt"


def bpf_node_path(cid: str) -> Path:
    """Companion per-node biophysical features aligned to the TRAIN residue graph."""
    return BPF_NODE_CACHE / f"{cid}.pt"


def bpf_node_dms_path(cid: str) -> Path:
    """Companion per-node biophysical features aligned to the DMS eval residue graph; falls
    back to the train-aligned cache when dms_graph_path fell back to GRAPH_CACHE."""
    p = BPF_NODE_DMS_CACHE / f"{cid}.pt"
    if p.exists():
        return p
    return BPF_NODE_CACHE / f"{cid}.pt"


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
# Bare dataclass defaults reproduce the OLD alanine-only v3 behaviour (mutation_mode=ala,
# label_mode=ord3, n_classes=3); the shipped config files (configs/default.yaml, ...) override them.
# --------------------------------------------------------------------------- #
from dataclasses import asdict, dataclass, field, fields, is_dataclass  # noqa: E402

CONFIG_DIR = HERE / "configs"


@dataclass
class DataCfg:
    mutation_mode: str = "ala"          # {"ala","all"} -- which AA columns to use
    train_source: str = "foldx"         # {"foldx","skempi","dms","dms+skempi"} -- which graphs/labels
                                        # to TRAIN on (val/eval is always DMS; "skempi" = fine-tune on
                                        # SKEMPI v2; "dms" = fine-tune on DMS train-folds under CV;
                                        # "dms+skempi" = DIRECT supervision on real ΔΔG = in-fold DMS
                                        # UNION the leak-free SKEMPI pool (Phase-I). cont mode only)
    ddgsrc_interactions: str = "all"    # train_source=ddgsrc ONLY: which DB complexes to TRAIN on.
                                        # "all" = every ddg_sources single-mut complex (incl. SKEMPI PPI);
                                        # "abag_tcr" = keep ONLY abag + tcr_pmhc interactions (drops general
                                        # protein-protein PPI; abag/tcr SKEMPI complexes STAY). Filter is by
                                        # cache/ddgsrc_interactions.json (DDGSRC_INTERACTIONS_JSON).
    foldx_cache_override: str = ""      # DIAGNOSTIC: if set + label_source=foldx + cont mode, TRAIN FoldX
                                        # from THIS graph dir instead of REG_GRAPH_CACHE (same graphs, a
                                        # SPARSIFIED mask -- density controls for the ddgsrc-vs-FoldX gap;
                                        # build_foldx_sparsified.py). "" = off (normal graphs_reg).
    label_mode: str = "ord3"            # {"ord3","bin0","ord3dms","reg","distribution"} -- ord3 =
                                        # 3-class ordinal band (DDG_LO/DDG_HI); bin0 = binary at ΔΔG=0
                                        # (-> BIN_* caches, needs n_classes=2); ord3dms = 3-class
                                        # with DMS-scale cutoffs (0/1) for DMS/SBE while FoldX
                                        # reuses GRAPH_CACHE; reg = CONTINUOUS-ΔΔG regression
                                        # (Huber, needs n_classes=1 + train.loss=huber);
                                        # distribution = predict a ΔΔG DISTRIBUTION over n_classes
                                        # uniform bins on [dist_lo, dist_hi] (distogram-style CE,
                                        # needs n_classes>1 + train.loss=distribution_ce). Reuses the
                                        # reg data path (graphs_reg continuous ΔΔG, binned in the loss).
    dist_lo: float = -4.0               # distribution mode: lower edge of the ΔΔG bin range (kcal/mol)
    dist_hi: float = 8.0                # distribution mode: upper edge of the ΔΔG bin range (kcal/mol)
    bin_scheme: str = "uniform"         # distribution mode bin layout: "uniform" (n_classes bins on
                                        # [dist_lo,dist_hi]) or a NON-UNIFORM equal-frequency scheme
                                        # {"nu24","nu15"} (config.DIST_BIN_SCHEMES; 0 = hard edge,
                                        # wide stab bins for class balance). n_classes must match the
                                        # scheme's bin count (nu24->24, nu15->15). Works with
                                        # train.loss in {distribution_ce, distribution_emd}.
    label_source: str = "foldx"         # reg-mode TRAIN label source (full set in _ENUMS). Points:
                                        # foldx/baddg/promptddg/modelpred/modelpred_self, mean, gls; mixes: foldx+gp,
                                        # foldx+baddg[+promptddg[+p1pred[+rde]]] (the +p1pred 4-mix = current DEFAULT).
                                        # foldx+gp = SAbDab graphs_reg UNION general_protein graphs_reg
                                        # mean/gls = per-fold teacher-consensus caches (build_teacher_consensus.py)
                                        # TRAIN label source: foldx = cache/graphs_reg (FoldX ΔΔG,
                                        # default); baddg = cache/graphs_baddg (BA-DDG ΔΔG); modelpred
                                        # = cache/graphs_modelpred (esm_reg 5-fold ENSEMBLE ΔΔG);
                                        # modelpred_self = cache/graphs_modelpred_f{cv_fold} (best-model
                                        # fold_n's OWN ΔΔG -> LEAK-FREE self-distillation per fold).
                                        # foldx+baddg = per-(epoch,cid) RANDOM mix of FoldX vs BA-DDG
                                        # labels (each complex's chosen source labels ALL its muts;
                                        # re-drawn every epoch). All share nodes/mask; only y differs.
    mix_prob: float = 0.5               # foldx+baddg: per-(epoch,cid) P(use BA-DDG); else FoldX. cids
                                        # lacking a BA-DDG graph are always FoldX.
    mix_seed: int = -1                  # foldx+baddg: coin seed; -1 -> fall back to train.seed
    test_source: str = "dms"            # {"dms","sbe"} -- held-out TEST set watched each epoch.
                                        # "dms": the antigen-cluster CV holdout fold (legacy).
                                        # "sbe": the SBE designed-antibody DMS sets (unseen targets);
                                        # then ALL DMS goes to the val/meta loop (set cv_folds=0).


@dataclass
class ModelCfg:
    dim: int = 128
    layers: int = 4
    edge_dim: int = 2
    update_coords: bool = True
    gnn_type: str = "egnn"              # message-passing layer: egnn (E(3)-equivariant) | gin | gcn | gat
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
    # --- per-node torsion-angle features added to the node init (additive, projected) ---
    use_torsion: bool = False           # True -> add tors_proj(tors_feat[N,14]) to node init
    torsion_dim: int = TORSION_DIM      # sin/cos of phi/psi/omega/chi1..chi4 = 14
    # --- per-node BIOPHYSICAL features added to the node init (additive, projected; like torsion).
    #     ONE 16-channel cache (build_bpf_node_feats.py); bpf_groups slices active columns per arm.
    #     "all"=every channel, "geom"=SASA+contacts+SSE+packing, "phys"=WT charge/hydropathy/volume,
    #     or a '+'-joined finer set (sasa/contacts/sse/packing) for attribution. ---
    use_bpf: bool = False               # True -> add bpf_proj(bpf_feat[:, sel_cols]) to node init
    bpf_groups: str = "all"             # which BPF channel groups to use (config.bpf_select_cols)
    bpf_dim: int = BPF_DIM              # full cache width (16); the model slices to bpf_groups' cols
    # --- antibody-PLM node features: ab variable-domain nodes use an antibody LM, the
    #     rest (antigen + ab constant domain) use ESM2. Requires use_esm=true. ---
    use_ab_plm: bool = False            # True -> ab_proj(ab_feat) on ab V-dom nodes, esm_proj elsewhere
    ab_plm_model: str = ""              # {antiberty,ablang1,ablang2,igbert,igt5}; selects the node cache
    ab_plm_dim: int = 0                 # the chosen ab-PLM embedding dim (see AB_PLM_DIM)
    # --- ESM2-only baseline: a plain MLP on the WT embedding, NO structure/EGNN ---
    esm_only: bool = False              # True -> ESMOnly(esm_feat[N,1280]) MLP; ignores all structural kwargs
    esm_hidden: int = 512               # ESMOnly MLP width
    esm_layers: int = 2                 # ESMOnly MLP depth (>=1; 1 = linear probe)
    # --- graph-level dG head (jointly trained with the residue ddG head) ---
    use_dg_head: bool = False           # True -> add attention-pooled graph-level dG 3-class head
    dg_pool: str = "attn"               # node->graph dG pooling: {"attn","sum","mean"}
    dg_att_dim: int = 64                # attention-pool hidden dim (dg_pool="attn")
    # --- pooled readout (vs per-node residue readout): predict each mutation from the
    #     graph-pooled vector g + the pre-EGNN per-residue identity h0. Tests the value of
    #     v5's no-pooling, residue-local readout. EGNN-only; same [N,20,3] head shape/loss. ---
    pool_readout: bool = False          # True -> pooled-graph readout (vs per-node residue readout)
    pool_readout_pool: str = "mean"     # node->graph pooling for the readout: {"mean","sum","attn"}
    use_sgn_head: bool = False          # SGN: add per-cell log-variance head (heteroscedastic NLL)
    # --- LWS (Kang et al. 2020): learnable per-ΔΔG-bin logit scale for decoupled phase-2. Frozen
    #     backbone+head; only this [n_classes] scale is trained (class-balanced) to re-surface the
    #     rare stabilizing bins without touching the bulk representation. distribution head only. ---
    lws: bool = False                   # True -> add lws_scale[n_classes]; logits *= lws_scale
    # --- ProteinMPNN-encoder backbone (MPNNDist): replaces the EGNN backbone with the pretrained
    #     ProteinMPNN encoder over the full-complex backbone + ESM2 fusion -> distribution head.
    #     Requires use_esm=true (WT identity comes from ESM2) + label_mode=distribution. ---
    use_mpnn: bool = False              # True -> MPNNDist (egnn/mpnn.py); ignores EGNN/atom kwargs
    mpnn_weights: str = ""              # path to pretrained ProteinMPNN ckpt; "" -> C.MPNN_WEIGHTS
    mpnn_hidden: int = 128             # encoder hidden dim (= model.dim; v_48_020 = 128)
    mpnn_layers: int = 3              # encoder message-passing layers (v_48_020 = 3)
    mpnn_k: int = 48                   # kNN neighbours (v_48_020 = 48)
    mpnn_noise: float = 0.0            # encoder backbone Gaussian augmentation (augment_eps)
    mpnn_freeze: bool = False          # True -> freeze encoder (head-only); default = full finetune
    # --- ProteinMPNN inverse-folding per-residue log-probs as an additive node feature (EGNN.if_proj),
    #     attached like ESM2 (data_prep/build_if_logits.py -> cache/if_logits; dataset.attach_if). The
    #     [N,20] structure-conditioned log P(aa|structure) is projected and added to the node init,
    #     then the shared LayerNorm normalises it together with ESM (same path, no separate scaling). ---
    use_if: bool = False               # True -> add IF-logit node feature (EGNN.if_proj)
    if_unbound: bool = False           # True -> also feed the chain-alone (unbound) log-probs -> 40-d input
    # eq.(8) IF-derived binding ΔΔG [N,20] node feature (EGNN.ddg_proj): ΔΔG(res,aa) =
    # -RT*((bound-unbound)[aa] - (bound-unbound)[WT]) computed on-the-fly from the if_logits already
    # attached; added ALONGSIDE if_proj (raw logits). Requires use_if=true AND if_unbound=true.
    use_ifddg: bool = False            # True -> add the eq.(8) ΔΔG node feature (EGNN.ddg_proj)
    # voxel 3D-CNN arm: replace the graph encoder with a per-residue 3D conv over the local atomic-density
    # grid (data_prep/build_voxel_grids.py). NO residue pooling. May keep use_if (adds if_proj). ---
    use_voxel: bool = False            # True -> VoxelCNN (build_model); needs cache/voxel_grids
    voxel_ch: int = 5                  # density channels (C,N,O,S,other)
    voxel_d: int = 16                  # grid side length
    # LoRA adapters (Hu et al. 2021) on nn.Linear: base weight/bias FROZEN, only low-rank lora_A/B
    # train -> preserves the pretrained representation (catastrophic-forgetting mitigation) when
    # fine-tuning on a small/shifted set (e.g. real DMS+SKEMPI ΔΔG). Injected in build_model; requires
    # train.init_ckpt (warm-start). Round-trips in model_kwargs so eval rebuilds the LoRA model.
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_targets: str = "all"          # "all" (every nn.Linear) | comma name-prefixes (e.g. "layers,head")
    # Crowd layer (Rodrigues & Pereira, AAAI-18) regression variant: instead of per-(epoch,cid) teacher
    # SWITCHING, all 4 teachers supervise every cell simultaneously through a per-teacher affine that
    # aligns their scale/bias to a shared bottleneck (LABEL-side inverse form; soft-bin distogram CE).
    # eval uses the bottleneck directly. Requires label_source=foldx+baddg+promptddg+p1pred + distribution.
    use_crowd_layer: bool = False
    crowd_transform: str = "SB"        # {"S","B","SB"} per-teacher scale / bias / both (paper: B best for reg)
    crowd_pertarget: bool = False      # False -> scalar s_t,b_t per teacher; True -> per-target 20-vector


@dataclass
class TrainCfg:
    epochs: int = 60
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 16
    loss: str = "emd"                   # {"emd","focal","huber"} -- huber = continuous-ΔΔG
                                        # regression (needs data.label_mode=reg, n_classes=1)
    huber_delta: float = 1.0            # Huber transition (L2 below |err|<delta, L1 above)
    huber_tail_weight: float = 0.0      # >0: tail-weighted/asymmetric Huber. cell loss *= 1 +
                                        # tail_weight*relu(tail_thresh - ΔΔG) -> up-weights the
                                        # rare STABILIZING tail (fixes its enrichment/ranking)
    huber_tail_thresh: float = 0.0      # weight targets below this (0 = all stabilizing; -0.5 strong)
    huber_stab_weight: float = 1.0      # FLAT stabilizer upweight: cells with ΔΔG < huber_stab_thresh
                                        # get their Huber loss * this constant (1.0 = off). Unlike the
                                        # tail ramp, every cell below the cutoff is boosted equally.
    huber_stab_thresh: float = -0.85    # cutoff for huber_stab_weight (default = stabilizing class edge)
    # --- per-epoch per-COMPLEX stab SUBSAMPLING (alternative to upweight): keep all ΔΔG<thresh
    # cells, randomly drop non-stab labeled cells so stab cells reach >= stab_subsample_frac of each
    # complex's retained labels (no-op if a complex is already above). Re-drawn every epoch.
    stab_subsample_frac: float = 0.0    # 0 = off; target stab fraction per complex (e.g. 0.10/0.20/0.30)
    # --- STAB-TAIL RANKING aux loss (egnn.losses.masked_stab_rank_loss): per-complex pairwise margin
    # that pushes true strong-stabilizers' tail-mass P[ΔΔG<thresh] above non-stabilizers' -> directly
    # targets EF@top-p% while distribution_ce keeps bulk. distribution mode only; added via aux_loss_fn.
    stab_rank_weight: float = 0.0       # 0 = off; λ scaling the stab-tail ranking term added to the loss
    stab_rank_thresh: float = -0.5      # stabilizer cutoff (pos = y<thresh); tail-mass = P[ΔΔG<thresh]
    stab_rank_margin: float = 0.1       # margin in the softplus(margin-(s_pos-s_neg)) pairwise term
    stab_rank_neg_cap: int = 20         # hardest-negatives per complex (highest tail-mass non-stabilizers)
    # --- WITHIN-POSITION pairwise-difference aux (egnn.losses.within_position_pair_loss): matches the
    # predicted E[ΔΔG] DIFFERENCE between measured AAs at each residue to the FoldX difference (Huber).
    # Teaches the within-position 20-AA ranking (= the eval metric) on FoldX's dense saturation grid.
    # distribution mode only; composes with distribution_ce (main) + stab_rank aux.
    wpp_weight: float = 0.0             # 0 = off; λ scaling the within-position pairwise-difference term
    wpp_beta: float = 1.0              # Huber (smooth-L1) transition point (kcal/mol)
    # --- ddgsrc single-mut fine-tune (train_source=dms+ddgsrc): DB augmented SINGLES. ddg-kind cells ->
    # distogram-CE (mask); ranking-kind cells -> within-complex RankNet on expected ΔΔG (rank_mask).
    ddgsrc_rank_weight: float = 1.0     # λ scaling the within-complex ranking term (ranking-kind cells)
    ddgsrc_rank_tau: float = 1.0        # RankNet temperature
    ddgsrc_rank_gap: float = 0.25       # min |Δy| for a pair to count (drops near-ties / censored)
    ddgsrc_rank_gap_cap: float = 2.0    # per-pair weight = min(|Δy|, gap_cap)
    ddgsrc_rank_nonbinder_cap: int = 128  # subsample non-binders per complex before pairing
    ddgsrc_rank_min_variants: int = 2   # skip complexes with < this many ranking cells
    foldx_replay_frac: float = 0.0      # optional FoldX replay fraction (anti-forgetting); 0 = off
    stab_subsample_thresh: float = -0.85
    # --- auxiliary LISTWISE (ListMLE) ranking loss: per-complex ΔΔG-order learning. Counters the
    # absolute-fit Huber/CE loss mis-ranking the rare STABILIZING tail. Requires a continuous-ΔΔG
    # label_mode (reg or distribution). Each step, per complex, samples ranking_n_lists short lists:
    # a random stabilizing ANCHOR then a random >=ranking_gap upward walk; ListMLE on each. The aux
    # term is added (weighted) to the training loss in EVERY step path (standard/L2RW/MW-Net/SGN).
    ranking_loss_weight: float = 0.0    # 0 = off; >0 enables and scales the aux ranking term
    ranking_anchor_thresh: float = -0.5 # anchor = random cell with ΔΔG < this (the stabilizer)
    ranking_anchor_fallback: float = 0.0  # if no cell < anchor_thresh, anchor from ΔΔG < this; else skip complex
    ranking_gap: float = 0.5            # min ΔΔG spacing between consecutive list items (so all >= gap apart)
    ranking_list_size: int = 5          # target list length (anchor + up to size-1 more)
    ranking_min_list: int = 2           # skip a list shorter than this (a lone anchor cannot be ranked)
    ranking_n_lists: int = 10           # lists sampled per complex per step (re-drawn each step)
    # ranking loss FAMILY + MAIN-loss mode. type=listnet -> full-list intra-complex ListNet (top-1
    # Plackett-Luce CE over ALL of a complex's labelled cells; tau_true<1 = top-heavy). type=listmle
    # -> the short anchored ListMLE above. ranking_main_ratio>0 makes the ranking loss the MAIN loss:
    # the mean-loss (distribution_ce) becomes an auxiliary whose weight is RECOMPUTED every step from
    # the two losses' detached magnitudes so the ACTUAL contributed values are ranking:CE = ratio:1
    # (not a fixed weight). Standard step only (no metalearn/sgn/dg_head).
    ranking_loss_type: str = "listmle"  # {"listmle","listnet"}
    listnet_tau_pred: float = 1.0       # ListNet temperature on predicted scores (-E[ΔΔG])
    listnet_tau_true: float = 1.0       # ListNet temperature on the label target softmax(-ΔΔG); <1 = top-heavy
    ranking_main_ratio: float = 0.0     # 0 = ranking is auxiliary (additive weight). >0 = ranking is MAIN;
                                        # distribution_ce dynamically rescaled so value(ranking):value(CE)=ratio:1
    ranking_ce_free: bool = False       # True -> ListNet is the SOLE training loss (NO CE at all);
                                        # works in the standard step (mean ListNet) AND under L2RW metalearn
                                        # (per-complex ListNet base + ListNet DMS meta-val). Overrides ratio.
    # --- SGN (Shifted Gaussian Noise) robust regression on noisy FoldX labels (ICLR'24) ---
    # Master switch; mutually exclusive with use_metalearn (both are reweighting algorithms).
    # Requires reg label_mode + model.use_sgn_head. heteroscedastic NLL (reweighting) + EMA
    # label correction (shift target toward an EMA network's prediction). Eval uses the EMA net.
    use_sgn: bool = False
    sgn_ema_decay: float = 0.999        # EMA weight-averaging decay for the teacher/label net
    sgn_alpha: float = 0.99             # label-shift schedule: t' = α^e·t + (1-α^e)·μ_EMA
                                        # (e=epoch; α=1 -> no correction = heteroscedastic-only)
    sgn_logvar_min: float = -7.0        # clamp on predicted log-variance (stability)
    sgn_logvar_max: float = 7.0
    gamma: float = 2.0
    alpha: bool = True                  # inverse-freq class weights
    alpha_power: float = 1.0
    select_metric: str = "macro_f1"     # {macro_f1, acc, auroc_destab, auroc_stab, mean_auroc,
                                        # spearman, enrich}  (spearman = reg: pooled Spearman(pred,ΔΔG);
                                        # enrich = dist: per-target MEAN EF@10% for exp ΔΔG<-0.5,
                                        # ranked by tail-mass P[ΔΔG<-0.5] -- stab-enrichment selection)
    select_on: str = "val"              # checkpoint-selection set: {"val"(meta), "test"(held-out)}
    patience: int = 15
    save_epoch_ckpts: bool = False      # if true, also write run_dir/ep{e}.pt EVERY epoch (for
                                        # fixed-epoch per-epoch OOF analysis; large -- clean up after)
    num_workers: int = 4
    seed: int = 0
    max_graphs: int = 0
    init_ckpt: str = ""                 # path to a best.pt: load model_state before training
                                        # (fine-tune); "" = train from scratch
    init_ckpt_partial: bool = False     # True -> load init_ckpt by NAME (strict=False) and SKIP the
                                        # model_kwargs-equality check, so a SUPER-SET architecture (e.g.
                                        # +ESM esm_proj) can warm-start its shared EGNN from a no-ESM
                                        # pretrain (new params keep their init). For adding a feature axis.
    # --- decoupled phase-2 (Kang et al. 2020 cRT/LWS): freeze the phase-1 representation, retrain
    #     only the classifier (final head Linear, cRT) or only model.lws scale (LWS) with a
    #     class-balanced bin loss, to re-surface the rare stabilizing tail without moving bulk. ---
    freeze_encoder: bool = False        # True -> freeze all params except the final head Linear
                                        # (cRT) or model.lws_scale (when model.lws); needs init_ckpt
    classbalance_beta: float = 0.0      # >0 -> per-ΔΔG-bin class-balanced alpha (Cui et al. 2019,
                                        # effective number (1-β^n)/(1-β)) for distribution_ce; 0 = off
    # --- meta-learning example reweighting (Ren et al. 2018) ---
    use_metalearn: bool = True          # DEFAULT = L2RW meta-learning (reweight FoldX train by DMS-val
                                        # loss). SGN (use_sgn) and plain are opt-in; set false to disable.
    teacher_mixture: bool = False       # replace the stochastic 4-mix SWITCHING with ONE combined label:
                                        # each cell's target = MEAN over the 4 teachers' soft-bin distograms
                                        # (E_t[CE(p,softbin(y_t))] = CE(p, mean_t softbin(y_t)), i.e. the
                                        # de-randomised switching target). Reuses the crowd teacher loading
                                        # (y_multi); trains via masked_distribution_ce_target. Requires
                                        # label_source=foldx+baddg+promptddg+p1pred + label_mode=distribution
                                        # + use_metalearn=false + model.use_crowd_layer=false.
    mixture_align: bool = True          # teacher_mixture: scale-align each teacher (z-score -> FoldX moments,
                                        # teacher_align_moments.json) before soft-binning (else raw). Aligned
                                        # = fair equal-weight combine; raw = faithful de-randomisation.
    meta_lr: float = 1e-3               # virtual SGD step size alpha (~ train.lr)
    meta_val_batch: int = 0             # 0 = full DMS set every step; >0 = sample K complexes
    meta_val_source: str = "dms"        # {"dms","skempi","dms+skempi"} reweighting target;
                                        # dms+skempi = DMS meta folds UNION SKEMPI pool (leak-free)
    meta_val_skempi_abag: bool = False  # for meta_val_source in {skempi, dms+skempi}: True -> AB/AG-only
                                        # leak-free pool (metaval_abag_labels.json); False -> full pool (all PPI types)
    meta_val_cap: int = 10              # (skempi) per-complex per-step round-robin cap K (balanced cells)
    meta_val_balance: bool = True       # (skempi) class-balance the meta-val via BalancedCellSampler
                                        # (per-complex rarest-class-first, cap K). False = FULL meta-val
                                        # mask every step (no class-imbalance handling; destab-heavy).
    meta_val_stab_balance: bool = False # per-complex stab-balanced meta-val mask: keep ALL stabilizer
                                        # cells (ΔΔG<0) + a FRESH equal-count random destab subset each
                                        # step (StabBalancedSampler). Counters val imbalance by SUBSAMPLING
                                        # the majority; auto-disables meta_val_alpha (no double balancing).
    meta_val_alpha: bool = True         # apply the (FoldX inverse-freq) class alpha to the META-VAL loss
                                        # too. False -> unweighted meta-val (avoid double stab over-emphasis
                                        # when the meta-val is already class-balanced, e.g. skempi)
    meta_weight_unit: str = "complex"   # reweight granularity {"complex","entry"}; every shipped
                                        # metalearn config overrides this to "entry" (per-mutation:
                                        # one weight per (residue,target-AA) cell) -- the effective
                                        # default. "entry" avoids the Ren2018 all-zero collapse that
                                        # the few-units-per-batch "complex" granularity risks.
    meta_holdout_n: int = 0             # >0: hold out K random DMS complexes as a leak-free test
    meta_n_folds: int = 0               # >0: K-fold CV over DMS complexes (overrides meta_holdout_n)
    meta_fold: int = 0                  # which fold index is the TEST set (0..meta_n_folds-1)
    meta_weight_mode: str = "l2rw"      # {"l2rw"=clamp(>=0)+L1 (Ren2018), "softmax"=soft, no hard 0s}
    meta_temp: float = 1.0              # softmax temperature on standardized -grad_eps (higher=softer)
    meta_method: str = "l2rw"           # {"l2rw"(Ren 2018), "mwnet"(Shu 2019 Meta-Weight-Net),
                                        #  "ieg"(Zhang 2020, re-weight + re-label; see below)}
    meta_wnet_hidden: int = 100         # MW-Net hidden units (1-layer MLP)
    meta_wnet_lr: float = 1e-3          # MW-Net (Theta) optimizer lr (beta)
    # --- IEG (Zhang et al. CVPR 2020, "Distilling Effective Supervision from Severe Label Noise"):
    # meta re-WEIGHT (omega) + meta re-LABEL (lambda) on the distribution head. Augmentation-consistency
    # pseudo-labels g(x) let noisy 4-mix cells be RE-LABELED (kept, corrected toward the DMS+SKEMPI probe)
    # instead of only zero-weighted -- targets the L2RW strong-stab-tail collapse. meta_method="ieg";
    # requires label_mode=distribution + a DMS meta-val. See metalearn.ieg_step. ---
    ieg_aug_coord_sigma: float = 0.3    # Angstrom std of CA-coordinate (pos) Gaussian jitter per aug view
    ieg_n_aug: int = 2                  # K augmentation views for pseudo-label g(x) + KL consistency
    ieg_temp: float = 0.5               # temperature sharpening of g(x) (1.0 = off)
    ieg_consistency_weight: float = 1.0 # k: weight of the KL augmentation-consistency loss
    ieg_lambda_init: float = 0.9        # lambda0: re-label init (0.9 = lean to original 4-mix label)
    ieg_relabel_unit: str = "entry"     # lambda granularity {"entry"(per (residue,AA) cell),"node","complex"}
    ieg_warmup_epochs: int = 5          # epochs of standard (no-meta) distribution-CE before IEG kicks in
    # v2 (eq.9) protein-safe MANIFOLD mixup: interpolate EGNN node embeddings h (NOT raw coords/seq --
    # avoids structure distortion), pooled probe(clean)+train, convex-combo-of-losses CE. Added to the
    # ieg_step loss as w_mix*L_mix. See metalearn.ieg_step / plan section 7.
    ieg_use_mixup: bool = False         # enable v2 manifold mixup (off = v1)
    ieg_mixup_alpha: float = 0.2        # Beta(alpha,alpha) mixing coefficient (PDF: 0.2-0.4)
    ieg_mixup_weight: float = 1.0       # w_mix: weight of the manifold-mixup loss term
    ieg_mixup_probe_k: int = 4          # # probe complexes sampled/step to pool with train (0 = train-only)
    # --- per-step reference-shift AUGMENTATION of the DMS meta-val (metaval_refshift.py) ---
    # Each step, re-reference <=cap residues/CDR (>=4.5A apart, widest mutant-ddG spread, band-feasible)
    # to a fresh new "WT" drawn from {measured non-WT mutant : mult*KD_wt < KD < kd_max} with
    # P prop. exp(BLOSUM62(WT,ref)/temp); all that residue's ddGs shift by -ddG(ref). Re-drawn per step
    # -> the L2RW meta target is a diverse, stabilizer-enriched DMS distribution. meta_val_source=dms only.
    metaval_refshift: bool = False      # enable per-step DMS meta-val reference-shift
    metaval_refshift_spec: str = ""     # spec JSON path; "" -> build from mult/cap (cached)
    metaval_refshift_mult: float = 5.0  # reference KD lower bound = mult * WT KD
    metaval_refshift_kdmax: float = 1000.0   # reference KD upper bound (nM)
    metaval_refshift_cap: int = 2       # max re-referenced residues per CDR
    metaval_refshift_temp: float = 1.0  # BLOSUM sampling temperature (T->0 conservative, T->inf uniform)
    # --- ALSO reference-shift the FoldX TRAIN batch each step (TrainRefShiftSampler). No KD, so the
    # ref is drawn from each selected antibody residue's TOP-train_refshift_top_frac highest-ddG point
    # mutations, BLOSUM-weighted (temp=metaval_refshift_temp). Selection = build_train_shift_spec.py
    # (antibody-side residues, >=4.5A apart, cap 6 paired/scFv, 3 nanobody). Consistent input+label. ---
    train_refshift: bool = False        # enable per-step reference-shift of the FoldX train batch
    train_refshift_spec: str = ""       # spec JSON; "" -> C.CACHE_DIR/"train_shift_spec.json"
    train_refshift_top_frac: float = 0.3  # ref drawn from the top-frac highest-ddG mutations
    # --- graph-level dG head: SCALAR score trained by margin ranking (model.use_dg_head) ---
    dg_loss_weight: float = 1.0         # weight of the dG ranking pass (relative to ddG; LR-scaled)
    dg_margin: float = 1.0              # MarginRankingLoss margin (score-scale)
    dg_pair_min_fold: float = 10.0      # only pair samples >= this fold-difference in affinity (Kd)
    dg_intra_per_cluster: int = 10      # >0: also add intra-antigen-cluster pairs, <=K per antigen cluster (K=10 ~ 1:1 intra:inter on train); 0 = inter only
    dg_batch_pairs: int = 32            # pairs per dG-ranking batch (2x graphs)
    dg_match_rounds: int = 4            # re-draw rounds: pick 1 rep / (ab,ag) group, match, retry leftovers
    dg_max_pairs: int = 0               # >0: cap training pairs per epoch (speed)
    # --- CDR-90% cluster epoch sampling (de-bias antibody-family over-representation) ---
    cluster_sample: bool = False        # reg only: each epoch draw 1 random member per CDR-90% cluster
    cluster_tsv: str = ""               # cluster TSV (complex_id->cluster_rep); "" -> C.CDR_CLUSTER90_FOLDX
    # --- antigen-cluster grouped K-fold CV (held-out test by antigen 40% seq-id) ---
    cv_folds: int = 0                   # >0: group DMS (ddG) and affinity (dG) eval sets into K antigen-clustered folds (0 = legacy no-holdout / random meta CV)
    cv_fold: int = 0                    # which fold index is the held-out TEST set (0..cv_folds-1)
    select_skempi: bool = False         # >best checkpoint by pooled Spearman on the leak-free
                                        # SKEMPI AB/AG eval set (bench/skempi/rows.csv) instead of
                                        # the DMS metric. Use with cv_folds=0 + meta_val_source=dms
                                        # (all DMS single-point in the meta loop) to train an
                                        # esm_reg dedicated to the SKEMPI benchmark.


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
class DPOCfg:
    """Direct Preference Optimization (Rafailov et al. 2023) on the residue ddG head.
    The policy and the frozen reference are BOTH the v5 ddG model; preference pairs are
    formed WITHIN a residue (same graph node) between two target AAs whose DMS class
    differs (lower class = more stabilizing = preferred). Because both completions share
    the same prompt (node), the policy's per-residue partition function cancels, so the
    implicit reward reduces to a per-AA score difference. Eval/held-out is antigen-cluster
    grouped (group_kfold_by_cluster), identical to the metalearn_*_ag CV protocol."""
    init_ckpt: str = "runs/v5_all_best.pt"  # v5 backbone = policy init AND frozen reference
    beta: float = 0.1                        # DPO KL strength (implicit-reward temperature)
    lr: float = 1e-5                         # small LR -> policy stays near the reference
    weight_decay: float = 0.0
    epochs: int = 50
    patience: int = 12
    freeze_backbone: bool = False            # True -> train head only (EGNN encoder frozen)
    # preference-pair construction:
    #   within_antibody -> pairs span DIFFERENT mutations of the SAME antibody, ordered by
    #     continuous DMS ddG (gap >= ddg_gap). Directly optimizes WITHIN-ANTIBODY ranking
    #     (== the per-antibody Spearman we care about).
    #   within_residue  -> pairs are two target AAs at the SAME residue, ordered by dms_class
    #     (gap >= class_gap). Optimizes within-position AA discrimination only.
    pair_mode: str = "within_antibody"       # {"within_antibody","within_residue"}
    ddg_gap: float = 1.0                     # (within_antibody) min |ddG| gap (kcal/mol) for a pair
    class_gap: int = 1                       # (within_residue) min dms_class gap (1 or 2) for a pair
    batch_cids: int = 4                      # accumulate DPO loss over this many complexes / step
    max_pairs_per_cid: int = 2000            # per-complex candidate pairs sampled each epoch
    score: str = "stab_minus_destab"         # per-AA preference score from the 3-class head
    sel_metric: str = "mean_ab_spearman"     # checkpoint selection: {"mean_ab_spearman","pooled_spearman"}
    select_on: str = "test"                  # selection set: {"val","test"(held-out)}
    cv_folds: int = 5                        # antigen-cluster grouped held-out folds (0 = no held-out)
    cv_fold: int = 0                         # held-out TEST fold index (--set dpo.cv_fold=$f)
    seed: int = 0


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    wandb: WandbCfg = field(default_factory=WandbCfg)
    dg: DGCfg = field(default_factory=DGCfg)
    dpo: DPOCfg = field(default_factory=DPOCfg)


_ENUMS = {
    "data.mutation_mode": {"ala", "all"},
    "data.train_source": {"foldx", "skempi", "dms", "dms+skempi", "dms+ddgsrc", "ddgsrc"},
    "data.ddgsrc_interactions": {"all", "abag_tcr"},
    "data.test_source": {"dms", "sbe"},
    "data.label_mode": {"ord3", "bin0", "ord3dms", "reg", "distribution"},
    "data.bin_scheme": {"uniform", "nu24", "nu15"},
    "data.label_source": {"foldx", "baddg", "promptddg", "modelpred", "modelpred_self",
                          "selfdistill", "foldx+gp",
                          "foldx+baddg", "foldx+baddg+promptddg",
                          "foldx+baddg+promptddg+p1pred", "foldx+baddg+promptddg+p1pred+rde",
                          "foldx+proteinmpnn+bacycle", "foldx+gp+proteinmpnn+bacycle",
                          "mean", "gls"},
    "train.loss": {"emd", "focal", "huber", "distribution_ce", "distribution_emd"},
    "train.ranking_loss_type": {"listmle", "listnet"},
    "train.select_metric": {"macro_f1", "acc", "auroc_destab", "auroc_stab", "mean_auroc",
                            "spearman", "enrich"},
    "model.ab_plm_model": {"", "antiberty", "ablang1", "ablang2", "igbert", "igt5"},
    "model.gnn_type": {"egnn", "gin", "gcn", "gat", "transformer"},
    "train.meta_weight_unit": {"complex", "entry"},
    "train.meta_val_source": {"dms", "skempi", "dms+skempi"},
    "train.meta_weight_mode": {"l2rw", "softmax"},
    "train.meta_method": {"l2rw", "mwnet", "ieg"},
    "train.ieg_relabel_unit": {"entry", "node", "complex"},
    "train.select_on": {"val", "test"},
    "model.atom_pool": {"attn", "mean"},
    "model.crowd_transform": {"S", "B", "SB"},
    "model.dg_pool": {"attn", "sum", "mean"},
    "dg.pool": {"attn", "sum", "mean"},
    "dpo.select_on": {"val", "test"},
    "dpo.score": {"stab_minus_destab", "neg_expected_class"},
    "dpo.pair_mode": {"within_antibody", "within_residue"},
    "dpo.sel_metric": {"mean_ab_spearman", "pooled_spearman"},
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
        dpo=_build_section(DPOCfg, raw.get("dpo", {})),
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
