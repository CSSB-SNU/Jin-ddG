"""Jin-DDG: per-residue, per-target-amino-acid ΔΔG of antibody-antigen binding.

Layout (2026-08-31). Everything here used to sit loose at the repository root, where an
`import config` from any of ~900 working scripts resolved by accident of the current directory.

    jinddg.config       paths, the two generation namespaces, and the configs/*.yaml loader
    jinddg.dataset      graph loading, collation, feature attachment; runs ProteinMPNN itself when
                        a complex has no cached inverse-folding logits
    jinddg.model        the EGNN (single mutations), the PairformerEpi epsilon head (multi), losses
    jinddg.train        the two trainers and the L2RW meta-reweighter
    jinddg.evaluation   the DMS evaluators, and the shared multi-mutation data layer
    jinddg.data         builds the caches from raw FoldX / DMS input. NOT part of this release:
                        training and inference read finished caches, and score.py featurises a PDB
                        file on its own. See the Training section of README.md.

Entry points run as modules so the package resolves from the repository root:

    python -m jinddg.train.train_model_single_mut ...   # configs/*.yaml is the base recipe
    python -m jinddg.train.train_model_multi_mut ...
    python -m jinddg.evaluation.eval_dms --ckpt ...
"""
