#!/usr/bin/env python3
"""Machine-readable registry of binding-ΔΔG data sources for the epistasis-DB build.

This is the collection-stage catalog approved in the plan (plans/mossy-pondering-rose.md):
gather EVERY usable binding-ΔΔG source (general-PPI + antibody-antigen, single AND multi),
categorized. Leakage is NOT applied here — it is deferred to the CV-split stage; each record
carries antigen metadata so leakage can be enforced later against the EXPERIMENTAL-label
antigens only (pseudo-label complexes never count). See memory `leakage-experimental-only-and-deferred`.

Every builder (build_landscape_labels.py, build_ppi_landscape_labels.py, build_abbind_multi_labels.py,
...) reads its Source entry from here so download URLs, structure PDBs, chain roles, label kind and
category live in ONE place. Nothing here does heavy work; it is pure data + tiny helpers.

Unified record schema written into cache/epistasis_labels.json train_val[]:
    {cid, ab, src, interaction, label_kind, structure_source, antigen, antigen_seq_hash,
     n_mut, binding, ddg_exp, muts:[{node_idx, aa_idx, wt_idx, mt_aa}, ...]}
Sign convention: ΔΔG>0 = weaker binding.  RT = config.RT = 0.593.
  real ΔΔG -> as-is ; Kd -> RT*ln(Kd_mut/Kd_wt) ; -log10Kd -> 1.364*Δ(-logKd) ;
  enrichment W -> -RT*ln(W) ; ELISA ratio -> -RT*ln(ratio).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from jinddg import config as C

# --------------------------------------------------------------------------- #
# staging roots (raw downloads live here; graphs/labels go into the cache dirs #
# used by the existing SKEMPI-style pipeline)                                  #
# --------------------------------------------------------------------------- #
RAW_DIR = C.CACHE_DIR / "ddg_sources_raw"          # downloaded repos / CSVs / supplements
RAW_PDB_DIR = RAW_DIR / "pdb"                       # fetched WT-complex structure PDBs (<pdbid>.pdb)
DDG_SOURCES_DIR = C.CACHE_DIR / "ddg_sources"       # built graphs/extra/labels per source
DDG_LABELS_JSON = C.CACHE_DIR / "ddg_sources_labels.json"   # pooled collection store (pre-split)

# per-stage caches for the generic source pipeline (mirror the SKEMPI cache layout, own namespace
# so SKEMPI graphs are never overwritten; cids are source-prefixed e.g. "abbind_1n8z_HL_A")
SRC_GRAPH_DIR = DDG_SOURCES_DIR / f"graphs{C.GRAPH_NS}"   # <cid>.pt  (SKEMPI graph schema)
SRC_EXTRA_DIR = DDG_SOURCES_DIR / "extra"           # <cid>.json residue_map
SRC_MPNN_DIR = DDG_SOURCES_DIR / "mpnn_struct"      # <cid>.pt  (N/CA/C/O + seq_map, ProteinMPNN schema)
SRC_IF_DIR = DDG_SOURCES_DIR / "if_logits"          # <cid>.pt  (bound+unbound IF log-probs)

RCSB_PDB_URL = "https://files.rcsb.org/download/{pdb}.pdb"


def source_raw_dir(key: str) -> Path:
    return RAW_DIR / key


def src_graph_path(cid: str) -> Path:
    return SRC_GRAPH_DIR / f"{cid}.pt"


def src_extra_path(cid: str) -> Path:
    return SRC_EXTRA_DIR / f"{cid}.json"


def src_mpnn_path(cid: str) -> Path:
    return SRC_MPNN_DIR / f"{cid}.pt"


def src_if_path(cid: str) -> Path:
    return SRC_IF_DIR / f"{cid}.pt"


# category enums used in the unified record ---------------------------------- #
INTERACTIONS = {"abag", "ppi", "tcr_pmhc", "hapten"}
LABEL_KINDS = {"ddg", "apparent_kd", "enrichment", "specificity", "proxy_ratio"}
STRUCT_SOURCES = {"experimental", "predicted"}
MULTIPLICITY = {"single", "multi", "both"}
TIERS = {"A", "B"}                                  # collection-stage keeps all; tier is advisory only


@dataclass
class Download:
    kind: str                                       # "git" | "curl" | "manual"
    url: str
    dest: str                                       # path relative to source_raw_dir(key)
    note: str = ""


@dataclass
class Struct:
    pdb: str                                         # RCSB id (or "PRED:<name>" when predicted)
    role: str                                        # "complex" | "apo_ab" | "apo_ag" | "template"
    chains: str = ""                                 # free-text chain map, e.g. "H,L=ab;A=HA1;B=HA2"
    note: str = ""


@dataclass
class Source:
    key: str
    name: str
    interaction: str                                # one of INTERACTIONS
    label_kind: str                                 # one of LABEL_KINDS
    structure_source: str                           # experimental | predicted
    multiplicity: str                               # single | multi | both
    tier: str                                        # A | B (advisory)
    eps_signal: str                                 # "direct" | "additive" | "n/a"
    antigen: str                                     # partner/antigen name (for split-time leakage meta)
    downloads: list[Download] = field(default_factory=list)
    structs: list[Struct] = field(default_factory=list)
    note: str = ""


# --------------------------------------------------------------------------- #
# THE CATALOG (plan §"종합 ΔΔG 데이터 카탈로그"). Collect all; leakage deferred. #
# --------------------------------------------------------------------------- #
SOURCES: list[Source] = [
    # ---- A. Antibody-antigen : combinatorial / multi (ε-critical) ----------- #
    Source(
        key="cr9114", name="CR9114 combinatorial affinity landscape (Phillips eLife 2021)",
        interaction="abag", label_kind="apparent_kd", structure_source="experimental",
        multiplicity="both", tier="A", eps_signal="direct", antigen="influenza_HA_stem",
        downloads=[Download("git", "https://github.com/klawrence26/bnab-landscapes",
                            "bnab-landscapes", "CR9114/ + CR6261/ -logKd tables")],
        structs=[Struct("4FQI", "complex", "H,L=ab;A=HA1;B=HA2", "H5 group-1, H1-assay proxy"),
                 Struct("4FQY", "complex", "H,L=ab;A=HA1;B=HA2", "H3 direct co-complex"),
                 Struct("4FQH", "apo_ab", "H,L=ab", "apo Fab for IF-unbound")],
        note="16 VH somatic toggles, IMGT numbering; H1 ~63.6k / H3 ~7.2k graded multi/antigen; fluB drop (censored)."),
    Source(
        key="ch65", name="CH65 combinatorial affinity landscape (Phillips eLife 2023)",
        interaction="abag", label_kind="apparent_kd", structure_source="experimental",
        multiplicity="both", tier="A", eps_signal="direct", antigen="influenza_HA_head",
        downloads=[Download("git", "https://github.com/amphilli/CH65-comblib",
                            "CH65-comblib", "-logKd tables + code")],
        structs=[Struct("5UGY", "complex", "verify", "CH65 Fab + SI06 H1 HA (only real complex)"),
                 Struct("4WUK", "apo_ab", "", "apo CH65 Fab"),
                 Struct("4HK0", "apo_ab", "", "apo UCA Fab"),
                 Struct("4HK3", "apo_ab", "", "apo intermediate Fab")],
        note="16 VH+VL toggles (2^16), 3 H1 antigens; ~62.9k graded multi/antigen; 3SM5 is OBSOLETE->5UGY."),
    Source(
        key="cr6261", name="CR6261 combinatorial affinity landscape (Phillips eLife 2021)",
        interaction="abag", label_kind="apparent_kd", structure_source="experimental",
        multiplicity="both", tier="A", eps_signal="direct", antigen="influenza_HA_stem",
        downloads=[Download("git", "https://github.com/klawrence26/bnab-landscapes",
                            "bnab-landscapes", "shared with cr9114")],
        structs=[Struct("3GBN", "complex", "verify", "CR6261 Fab + H1 HA (1918)")],
        note="11 VH toggles (2^11), 2 antigens; ~2.0k multi/antigen; co-cluster w/ cr9114 at split."),
    Source(
        key="abbind", name="AB-Bind database (Sirin 2016)",
        interaction="abag", label_kind="ddg", structure_source="experimental",
        multiplicity="both", tier="A", eps_signal="direct", antigen="mixed",
        downloads=[Download("curl",
                            "https://raw.githubusercontent.com/sarahsirin/AB-Bind-Database/master/AB-Bind_experimental_data.csv",
                            "AB-Bind_experimental_data.csv", "ddG kcal/mol, sign already matches (no flip)"),
                   Download("git", "https://github.com/sarahsirin/AB-Bind-Database",
                            "AB-Bind-Database", "repo PDBs (incl HM_ homology models)")],
        structs=[],  # per-system PDBs come from the repo (one <PDBID>.pdb per system)
        note="1101 total (645 single + 456 multi). Collect ALL (non-antibody/Fc + 1N8Z drops deferred to split)."),
    Source(
        key="abbibench", name="AbBiBench antibody-antigen binding benchmark (Zhao 2025)",
        interaction="abag", label_kind="enrichment", structure_source="experimental",
        multiplicity="both", tier="B", eps_signal="direct", antigen="mixed",
        downloads=[Download("git", "https://huggingface.co/datasets/AbBibench/Antibody_Binding_Benchmark_Dataset",
                            "AbBiBench", "all subsets (5a12/Ang2, 1mhp/integrin, etc.)")],
        structs=[], note="Collect all subsets; per-subset PDB in metadata (5A12, 1MHP, ...)."),
    Source(
        key="alphaseq_sars2", name="AlphaSeq SARS-CoV-2 combinatorial antibody (Engelhart 2022)",
        interaction="abag", label_kind="enrichment", structure_source="predicted",
        multiplicity="multi", tier="B", eps_signal="direct", antigen="SARS2_RBD",
        downloads=[Download("manual", "https://www.nature.com/articles/s41597-022-01779-4",
                            "alphaseq", "Sci Data 2022 supp; libraries AAYL49-52")],
        structs=[Struct("PRED:alphaseq", "complex", "", "no WT complex struct -> protenix/AF predict")],
        note="tens of thousands k=2,3 CDR multi; needs predicted structure (AbRank protenix pipeline)."),
    Source(
        key="igdesign", name="IgDesign (AbSci, Shanehsazzadeh 2023)",
        interaction="abag", label_kind="apparent_kd", structure_source="experimental",
        multiplicity="multi", tier="B", eps_signal="direct", antigen="mixed",
        downloads=[Download("git", "https://github.com/AbSciBio/igdesign", "igdesign", "SPR Kd, 8 systems")],
        structs=[], note="whole-CDR redesigns (high effective |M|); OOD; parent complex PDB per system."),
    Source(
        key="fep_addon", name="Protein FEP benchmark antibody add-on (2024)",
        interaction="abag", label_kind="ddg", structure_source="experimental",
        multiplicity="single", tier="A", eps_signal="n/a", antigen="mixed",
        downloads=[Download("git", "https://github.com/schrodinger/protein_fep_benchmark",
                            "protein_fep_benchmark", "3SKJ 18 + 5L6Y 6 single ddG")],
        structs=[Struct("3SKJ", "complex", "", "1C1-EphA2"), Struct("5L6Y", "complex", "", "tralokinumab-IL13")],
        note="external single-mut test set."),
    Source(
        key="flab_ab", name="FLAb antibody affinity DMS (Warszawski D44.1 / Koenig G6.31)",
        interaction="abag", label_kind="apparent_kd", structure_source="experimental",
        multiplicity="single", tier="B", eps_signal="n/a", antigen="mixed",
        downloads=[Download("git", "https://github.com/Graylab/FLAb", "FLAb", "data/binding/*.csv (pKd)")],
        structs=[Struct("1MLC", "complex", "A,C=L;B,D=H;E,F=lysozyme", "D44.1 + HEL"),
                 Struct("1MLB", "apo_ab", "A=L;B=H", "apo D44.1 Fab"),
                 Struct("2FJG", "complex", "V,W=VEGF;L,A=L;H,B=H", "G6 + VEGF (G6.31 proxy)")],
        note="single-position saturation only (no multi); single sanity."),
    Source(
        key="abdesign", name="AbDesign / NaturalAntibody (Janusz 2025)",
        interaction="abag", label_kind="proxy_ratio", structure_source="experimental",
        multiplicity="single", tier="B", eps_signal="n/a", antigen="mixed",
        downloads=[Download("manual", "https://naturalantibody.com/ab-design/", "abdesign",
                            "ELISA ratio; 14 WT complexes, 658 CDR-H3 single")],
        structs=[], note="all single (|M|>=2 = 0); ratio -> -RT*ln(ratio); parse_design logic reuse."),
    Source(
        key="andd", name="ANDD antibody/nanobody design dataset (2026)",
        interaction="abag", label_kind="apparent_kd", structure_source="experimental",
        multiplicity="single", tier="B", eps_signal="n/a", antigen="mixed",
        downloads=[Download("manual", "https://zenodo.org/records/18151718", "andd",
                            "9557 affinities / 8214 PDB; some predicted labels")],
        structs=[], note="distinct antibodies (not mutation ladders); affinity corpus."),

    # ---- B. General-PPI : combinatorial / multi (ε-critical, max leverage) -- #
    Source(
        key="gb1_olson", name="GB1 : IgG-Fc all singles+doubles (Olson 2014)",
        interaction="ppi", label_kind="enrichment", structure_source="experimental",
        multiplicity="both", tier="A", eps_signal="direct", antigen="IgG_Fc",
        downloads=[Download("curl", "https://mavedb.org/score-sets/urn:mavedb:00000105-a-1",
                            "gb1_olson", "MaveDB score set (also PMC4254498 supp-2.xlsx)")],
        structs=[Struct("1FCC", "complex", "A,B,C=Fc;? =GB1", "protein G C2 + IgG1 Fc"),
                 Struct("1PGA", "apo_ag", "A=GB1", "apo GB1")],
        note="~509,693 high-conf doubles, COMPLETE pairwise C(55,2); single highest leverage; W->-RT*ln(W)."),
    Source(
        key="gb1_wu", name="GB1 four-site combinatorial (Wu 2016)",
        interaction="ppi", label_kind="enrichment", structure_source="experimental",
        multiplicity="multi", tier="B", eps_signal="direct", antigen="IgG_Fc",
        downloads=[Download("git", "https://github.com/wchnicholas/ProteinGFourMutants",
                            "ProteinGFourMutants", "4-site 2/3/4-order fitness")],
        structs=[Struct("1FCC", "complex", "", "shared w/ gb1_olson"),
                 Struct("1PGA", "apo_ag", "", "apo GB1")],
        note="~149k variants at 4 positions (higher-order supplement)."),
    Source(
        key="kras_ddpca", name="KRAS x6 partners ddPCA (Weng/Lehner 2024)",
        interaction="ppi", label_kind="ddg", structure_source="experimental",
        multiplicity="multi", tier="A", eps_signal="additive", antigen="KRAS_effectors",
        downloads=[Download("git", "https://github.com/lehner-lab/krasddpcams",
                            "krasddpcams", "raw BindingPCA fitness + MoCHI energies")],
        structs=[Struct("6VJJ", "complex", "", "KRAS-RAF1 RBD"),
                 Struct("5O2S", "complex", "", "KRAS-DARPin K27"),
                 Struct("5O2T", "complex", "", "KRAS-DARPin K55")],
        note="~23,300 doubles/6 interfaces; GOTCHA: deposited ddG additive -> use RAW double fitness for ε."),
    Source(
        key="grb2_ddpca", name="GRB2-SH3 : GAB2 ddPCA (Faure 2022, doubledeepms)",
        interaction="ppi", label_kind="ddg", structure_source="experimental",
        multiplicity="multi", tier="A", eps_signal="additive", antigen="GAB2_peptide",
        downloads=[Download("git", "https://github.com/lehner-lab/doubledeepms",
                            "doubledeepms", "shared w/ psd95; GEO GSE184042 raw fitness")],
        structs=[Struct("2VWF", "complex", "A=SH3C;B=GAB2", "GRB2 C-terminal SH3 + GAB2 peptide")],
        note="thousands doubles; GOTCHA additive -> raw BindingPCA double fitness."),
    Source(
        key="psd95_ddpca", name="PSD95-PDZ3 : CRIPT ddPCA (Faure 2022, doubledeepms)",
        interaction="ppi", label_kind="ddg", structure_source="experimental",
        multiplicity="multi", tier="A", eps_signal="additive", antigen="CRIPT_peptide",
        downloads=[Download("git", "https://github.com/lehner-lab/doubledeepms",
                            "doubledeepms", "shared w/ grb2")],
        structs=[Struct("1BE9", "complex", "A=PDZ3;B=CRIPT", "PSD95 PDZ3 + CRIPT peptide")],
        note="thousands doubles; GOTCHA additive -> raw double fitness."),
    Source(
        key="pdz_family", name="PDZ domain family ddPCA panel (Lehner 2025 preprint)",
        interaction="ppi", label_kind="ddg", structure_source="experimental",
        multiplicity="multi", tier="B", eps_signal="additive", antigen="pdz_peptides",
        downloads=[Download("manual", "https://www.biorxiv.org/content/10.1101/2025.06.20.660748v1.full",
                            "pdz_family", "5 homologous PDZ domains singles+doubles")],
        structs=[Struct("1BE9", "complex", "", "confirm per-domain PDBs")],
        note="preprint; confirm structure ids + counts; GOTCHA additive."),
    Source(
        key="fos_jun", name="FOS : JUN deepPCA (Diss & Lehner 2018)",
        interaction="ppi", label_kind="enrichment", structure_source="experimental",
        multiplicity="multi", tier="B", eps_signal="direct", antigen="JUN_bZIP",
        downloads=[Download("manual", "https://elifesciences.org/articles/32472", "fos_jun",
                            "ProtaBank efoFATG74; cis+TRANS doubles")],
        structs=[Struct("1FOS", "complex", "E=FOS;F=JUN", "AP-1 bZIP (drop DNA chains)")],
        note=">120k pairs incl TRANS cross-interface; W->-RT*ln(W); UNIQUE cross-interface ε source."),
    Source(
        key="pard3_pare3", name="ParD3-ParE3 antitoxin interface (Laub 2020)",
        interaction="ppi", label_kind="specificity", structure_source="experimental",
        multiplicity="multi", tier="B", eps_signal="direct", antigen="ParE3",
        downloads=[Download("manual", "https://elifesciences.org/articles/60924", "pard3",
                            "GEO GSE153897; 835 doubles + 956 triples")],
        structs=[Struct("5CEG", "complex", "", "ParD3-ParE3 cognate co-crystal")],
        note="specificity/enrichment, NOT ddG-convertible -> ranking-only (label_kind=specificity)."),
    Source(
        key="bpti_protease", name="BPTI-protease combinatorial ΔΔG_bind (Shifman 2021)",
        interaction="ppi", label_kind="ddg", structure_source="experimental",
        multiplicity="both", tier="A", eps_signal="direct", antigen="serine_protease",
        downloads=[Download("manual", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8532158/", "bpti",
                            "~39k doubles ΔΔG_bind across 3 complexes")],
        structs=[Struct("3OTJ", "complex", "", "BPTI-mesotrypsin"),
                 Struct("1CBW", "complex", "", "BPTI-chymotrypsin"),
                 Struct("2R9P", "complex", "", "BPTI-trypsin (verify)")],
        note="real ΔΔG_bind; SKEMPI protease overlap -> quarantine at split (not now)."),
    Source(
        key="colicin_im", name="Colicin DNase-immunity DMC affinity (Kleanthous)",
        interaction="ppi", label_kind="ddg", structure_source="experimental",
        multiplicity="both", tier="B", eps_signal="direct", antigen="immunity_protein",
        downloads=[Download("manual", "https://www.rcsb.org/structure/1EMV", "colicin",
                            "hand-curate ~10-40 DMC pairs from JMB 1998/2008")],
        structs=[Struct("1EMV", "complex", "", "E9 DNase-Im9"),
                 Struct("1BXI", "complex", "", "Im9-colicin"),
                 Struct("2WPT", "complex", "", "E2 DNase-Im2")],
        note="small real-affinity anchor set."),

    # ---- B. General-PPI : single ------------------------------------------- #
    # (SKEMPI general-PPI single already wired via build_skempi_graphs; not re-listed.)

    # ---- C. TCR-pMHC ------------------------------------------------------- #
    Source(
        key="atlas_tcr", name="ATLAS TCR-pMHC affinity (Borrman 2017/2023)",
        interaction="tcr_pmhc", label_kind="ddg", structure_source="experimental",
        multiplicity="both", tier="B", eps_signal="direct", antigen="pMHC",
        downloads=[Download("manual", "https://atlas.ibbr.umd.edu/web/downloads.php", "atlas",
                            "ATLAS.tsv (Kd/SPR ΔG) + 123 template PDBs")],
        structs=[], note="multi = tens-hundreds (filter TCR/pep/MHC mutation cols); per-entry template PDB."),

    # ---- D. Separate category (hapten) : antibody-side pretrain only -------- #
    Source(
        key="fluorescein_4420", name="4-4-20 anti-fluorescein Tite-Seq (Adams 2016/2019)",
        interaction="hapten", label_kind="apparent_kd", structure_source="experimental",
        multiplicity="multi", tier="B", eps_signal="direct", antigen="fluorescein_hapten",
        downloads=[Download("manual", "https://elifesciences.org/articles/23156", "fluorescein",
                            "~1.1k doubles + 150 triples, real Kd")],
        structs=[Struct("1FLR", "complex", "", "4-4-20 Fv + fluorescein (ligand, not protein)")],
        note="antigen=small molecule -> NO protein-protein interface; antibody-side epistasis pretrain only. "
             "NOTE: this is the Adams-2019 paper mis-cited as 'CH65' in early scoping."),
]

BY_KEY = {s.key: s for s in SOURCES}


def sources(interaction: str | None = None, multiplicity: str | None = None,
            structure_source: str | None = None) -> list[Source]:
    """Filter the catalog by category axes (all optional)."""
    out = SOURCES
    if interaction:
        out = [s for s in out if s.interaction == interaction]
    if multiplicity:
        out = [s for s in out if s.multiplicity in (multiplicity, "both")]
    if structure_source:
        out = [s for s in out if s.structure_source == structure_source]
    return out


def all_pdb_ids() -> list[str]:
    """Distinct RCSB ids to fetch (skips predicted-structure placeholders)."""
    ids = set()
    for s in SOURCES:
        for st in s.structs:
            if not st.pdb.startswith("PRED:"):
                ids.add(st.pdb.upper())
    return sorted(ids)
