"""Jin-DDG: per-residue, per-target-amino-acid ΔΔG of antibody-antigen binding.

Layout (2026-08-31). Everything here used to sit loose at the repository root, where an
`import config` from any of ~900 working scripts resolved by accident of the current directory.

    jinddg.config       paths, namespaces, the generation guards
    jinddg.dataset      graph loading, collation, feature attachment
    jinddg.model         the model, its losses and the Pairformer epistasis head
    jinddg.data_prep    everything that builds a cache from raw FoldX / DMS / SKEMPI input
    jinddg.train     train.py, the epsilon-head trainer, the meta-learning reweighters
    jinddg.evaluation   the DMS / double / epsilon-head evaluators

Entry points run as modules so the package resolves from the repository root:

    python -m jinddg.train.train_model_single_mut --config configs/phase2_foldx_ml.yaml ...
    python -m jinddg.evaluation.eval_dms --ckpt ...
"""
