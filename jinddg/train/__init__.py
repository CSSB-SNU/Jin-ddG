"""The two trainers.

    train_model_single_mut   the EGNN on FoldX pseudo-labels, reweighted by L2RW against real DMS
    train_model_multi_mut    the PairformerEpi epsilon head on a FROZEN single-mutation backbone
    metalearn                the L2RW reweighting step both share
"""
