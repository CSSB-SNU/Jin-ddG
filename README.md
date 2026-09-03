# Jin-ddG

Predicts, for one antibody–antigen complex, a **distribution over ΔΔG for every
(interface residue, target amino acid) pair** — a full saturation scan in a single forward
pass. Trained by distillation on FoldX ΔΔG over SAbDab complexes, meta-learned against
experimental deep mutational scanning (DMS), and evaluated on DMS.

The head emits a 15-bin distribution per cell (`nu15`: five bins below ΔΔG = 0 and ten above,
with a hard edge at zero), which gives two read-outs from one prediction:

| read-out | quantity | used for |
|---|---|---|
| bulk | `E[ΔΔG]` | ranking mutations by predicted effect |
| tail | `P[ΔΔG < T]` | picking stabilizers, which a mean over a skewed distribution washes out |

A second head handles multiple mutations: the per-mutation distributions and a learned
residual ε are **convolved**, so a variant's prediction is the distribution of the sum rather
than a sum of point estimates.

## Layout

| path | role |
|---|---|
| `jinddg/config.py` | dataclass config, data roots, DMS roster, bin schemes, generation namespaces |
| `jinddg/dataset.py` | graph dataset + flat-batch collate; reads the FoldX ΔΔG tree and can run ProteinMPNN itself |
| `jinddg/model/model_single_mut.py` | EGNN backbone + per-cell distogram head |
| `jinddg/model/model_multi_mut.py` | `PairformerEpi`: pairwise ε residual on top of a frozen single-mutation model |
| `jinddg/model/team-gm` | vendored Pairformer blocks (git submodule; see `.gitmodules`) |
| `jinddg/train/train_model_single_mut.py` | single-mutation training loop |
| `jinddg/train/train_model_multi_mut.py` | ε-head training loop |
| `jinddg/train/losses.py` | distribution CE / EMD, plus the stabilizer-tail ranking aux loss |
| `jinddg/train/metalearn.py` | L2RW meta-reweighting |
| `jinddg/evaluation/` | DMS metrics, ε-head evaluation, multi-mutation data loaders |
| `configs/{data,model,train,wandb}.yaml` | the shipped recipe, one file per domain |
| `ckpt/MANIFEST.json` | provenance of the released weights |
| `run.slurm` | SLURM launchers |

Clone with the submodule:

```bash
git clone --recurse-submodules https://github.com/shp2001/Jin-ddG.git
# or, in an existing clone
git submodule update --init --recursive
```

## What this repository does not carry

- **Weights.** `ckpt/` holds a copy of the released model (623 MB); only its manifest is in the
  index. How the weights ship (release asset / LFS) is not settled — see `.gitignore`.
- **Caches, runs and figures.** `cache/`, `runs/` and `figures/` are rebuildable outputs.
- **The cache builders** (`jinddg/data/`). Nothing in the package imports them: `dataset.py`
  reads the FoldX tree and builds interface features on its own. They exist to reproduce the
  paper's caches from raw input and are kept out of the shipped package on purpose.
- **Absolute paths.** The package carries none; a recipient's data roots are declared once, in
  `configs/local.yaml` or the environment (below).

## Environment

```bash
export PATH="$HOME/.pixi/bin:$PATH"
CONDA_OVERRIDE_CUDA=12.0 pixi install     # on a node WITH internet
```

`CONDA_OVERRIDE_CUDA` forces CUDA-enabled PyTorch even when the solver runs on a GPU-less login
node. On a cluster, install once where there is internet and run everything else through the
scheduler; `run.slurm` wraps the common calls.

**Put the checkout on local disk, not a shared network home.** The environment is 145 packages /
~40k files, and `pixi install` is bound by per-file metadata operations rather than bandwidth: it
hardlinks from the package cache, so what costs time is *extracting* those files. Measured here,
same lockfile, cold cache:

| target filesystem | cold `pixi install` |
|---|---|
| local disk | **2 min 20 s** |
| shared network home (NFS) | 5 min 15 s |
| shared network home, before the dependency trim (234 pkgs / 57k files) | 29 min |

If the checkout must live on a network filesystem, point the package cache at local disk
(`export PIXI_CACHE_DIR=/local/scratch/rattler`) -- the extract then happens on the fast disk and
only the hardlinks land on the slow one.

## Data roots

`jinddg/config.py` resolves each external root as `$ENV` → `configs/local.yaml` → `<repo>/<name>`.
Create `configs/local.yaml` (gitignored) or export the variables:

| name | env var | what it is |
|---|---|---|
| `foldx` | `MLDDG_FOLDX` | the FoldX output tree (structures, ΔΔG, DMS tables) |
| `cache` | `MLDDG_CACHE` | every prepared input the model reads |
| `skempi_v2.csv` | `MLDDG_SKEMPI_CSV` | SKEMPI v2, `;`-delimited |
| `skempi_overlap_check` | `MLDDG_SKEMPI_OVERLAP` | the SKEMPI overlap audit tree |

Two further variables namespace the artifacts, so one checkout can hold several generations
without them overwriting each other: `MLGRAPH_NS` selects the graph caches and `MLRUN_NS` the
results tree (runs, figures, prediction dumps). The published generation is
`MLGRAPH_NS=_ctx6 MLRUN_NS=_nogipr`.

## Run

```bash
# single-mutation model; the shipped configs already encode the default recipe
python -m jinddg.train.train_model_single_mut --run-name v1

# any field can be overridden without editing a file
python -m jinddg.train.train_model_single_mut --run-name v1 \
    --set train.cv_fold=2 --set train.epochs=50 --set model.dim=256

# multiple-mutation ε head, on top of a frozen single-mutation checkpoint
python -m jinddg.train.train_model_multi_mut --init-ckpt runs/v1/best.pt --fold 0

# evaluation
python -m jinddg.evaluation.eval_dms --ckpt runs/v1/best.pt --split test
python -m jinddg.evaluation.eval_pairformer_epi --ckpt runs/eps/best.pt
```

`bash run.slurm {overfit|train <name>|eval <name> [split]}` submits the same calls through SLURM.

## Configuration

`configs/{data,model,train,wandb}.yaml` — one file per domain, holding the shipped recipe, so a
plain run needs no `--config` at all. Two ways to change it:

- `--set section.key=value`, repeatable, type-coerced and validated against the dataclasses
  (an unknown key or a bad enum raises rather than being ignored).
- `--config experiment.yaml`, an overlay naming any subset of sections and keys, applied on top of
  the base files; `--set` still wins over it.

The bin layouts live in `model.yaml` and the DMS roster in `data.yaml` — data tables, kept in the
config file of the domain they belong to rather than in code.

### What the shipped configs encode

| | |
|---|---|
| target | 15-bin `nu15` ΔΔG distribution (`data.label_mode=distribution`, `model.n_classes=15`) |
| labels | FoldX distillation (`data.label_source=foldx`) |
| features | ProteinMPNN interface logits, bound **and** unbound; no protein language model |
| backbone | EGNN, `model.dim=128`, `model.layers=4` |
| loss | distribution cross-entropy + a λ = 3 stabilizer-tail ranking term |
| training | L2RW meta-learning with a DMS meta-validation probe, 5-fold antigen-cluster CV |

The folds never split an antigen: complexes are clustered at 40 % antigen sequence identity, so
an antibody's antigen is never seen in training when that antibody is scored.
