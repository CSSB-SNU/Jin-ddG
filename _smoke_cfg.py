import sys
sys.path.insert(0, "/home/psh/MetaLearning")
import torch
import config as C
from egnn import EGNN, masked_emd_loss, masked_focal_loss
from dataset import mode_mask

c = C.apply_overrides(C.load_config(),
                      ["data.mutation_mode=all", "train.epochs=5", "model.dim=32"])
print("cfg:", c.data.mutation_mode, "n_targets", c.model.n_targets,
      "dim", c.model.dim, "loss", c.train.loss, "alpha_power", c.train.alpha_power)

m = EGNN(dim=c.model.dim, n_layers=2, n_targets=c.model.n_targets,
         n_classes=c.model.n_classes).eval()
N = 7
ei = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]])
batch = dict(aa_idx=torch.randint(0, 20, (N,)), side=torch.zeros(N, dtype=torch.long),
             pos=torch.randn(N, 3), edge_index=ei, edge_attr=torch.rand(ei.shape[1], 2))
out = m(batch)
print("logits shape:", tuple(out.shape), "(expect [7,20,3])")

y = torch.randint(0, 3, (N, 20))
mask = torch.zeros(N, 20); mask[:, 0] = 1; mask[0, 5] = 1
eff_all = mode_mask(mask, "all"); eff_ala = mode_mask(mask, "ala")
print("mask sums  all:", float(eff_all.sum()), " ala:", float(eff_ala.sum()),
      "(ala should == N =", N, ")")
le = masked_emd_loss(out, y, eff_all)
lf = masked_focal_loss(out, y, eff_ala, alpha=torch.tensor([2.0, 0.5, 1.0]))
print("emd:", round(float(le), 4), "focal:", round(float(lf), 4),
      "finite:", bool(torch.isfinite(le) and torch.isfinite(lf)))
print("SMOKE_OK")
