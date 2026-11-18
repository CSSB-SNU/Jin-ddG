"""Scoring the model against DMS measurements.

    eval_dms              SINGLE mutations, per (node, target-AA): Spearman / Pearson / MAE of the
                          decoded E[ΔΔG] against the measured ΔΔG, plus stabilizer enrichment from
                          the predicted partial expectation. Also called every epoch by the trainer -- this
                          is what picks the checkpoint.
    eval_pairformer_epi   MULTI mutations through the epsilon head, always beside the ADDITIVE
                          baseline (the same prediction with epsilon = 0), so what the epistasis
                          term actually contributes is separated rather than assumed.
    multi_mut_data        not an evaluator: the shared DMS label loaders, combo flattening and graph
                          geometry that the multi-mutation trainer, evaluator and scorer all read.
"""
