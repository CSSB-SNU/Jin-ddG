"""Scoring the model against DMS measurements.

    eval_dms              SINGLE mutations, per (node, target-AA): accuracy / macro-F1 / AUROC and,
                          for the distogram head, Spearman plus stabilizer enrichment. Also called
                          every epoch by the trainer -- this is what picks the checkpoint.
    eval_correlation      the same single-mutation scores against the continuous DMS ddG, reporting
                          Pearson/Spearman only (pooled and per antibody).
    eval_pairformer_epi   MULTI mutations through the epsilon head, always beside the ADDITIVE
                          baseline (the same prediction with epsilon = 0), so what the epistasis
                          term actually contributes is separated rather than assumed.
    multi_mut_data        not an evaluator: the shared DMS label loaders, combo flattening and graph
                          geometry that the multi-mutation trainer, evaluator and scorer all read.
"""
