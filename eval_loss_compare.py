#!/usr/bin/env python3
"""Before/after smoke check: average the self-supervised losses on our guitar
clips for stock mir-1k_g7 vs the fine-tuned checkpoint. RNG seeded identically
per model so the random pitch-shifts / augmentations match -> a fair comparison.
Lower = the model better satisfies PESTO's objective on guitar."""
import os, sys, torch
PF = os.path.abspath("pesto-full"); sys.path.insert(0, PF)
os.environ.setdefault("PROJECT_ROOT", os.path.abspath("."))
from hydra import initialize_config_dir, compose
import hydra.utils as hu
from src.utils import register_resolvers
register_resolvers()

STOCK = os.path.abspath("pesto/pesto/weights/mir-1k_g7.ckpt")
FT    = os.path.abspath("finetune_out/last.ckpt")
CSV   = os.path.abspath("guitar_train.csv")
overrides = [
    f"data.audio_files={CSV}", "data.bins_per_semitone=3", "data.n_bins=251",
    "data.center_bins=true", "data.gamma=7", "data.center=true",
    "data.hop_duration=10.0", "data.num_workers=0",
    "data.batch_size=256", "model.encoder.n_prefilt_layers=3",
    "model.encoder.prefilt_kernel_size=39", "model.encoder.n_bins_in=219",
    "model.encoder.output_dim=384", "callbacks=loss_weighting", "trainer=cpu",
    f"paths.root_dir={os.path.abspath('.')}", f"paths.output_dir={os.path.abspath('finetune_out')}",
]
with initialize_config_dir(config_dir=os.path.join(PF, "configs"), version_base="1.3"):
    cfg = compose(config_name="train", overrides=overrides)

dm = hu.instantiate(cfg.data); dm.prepare_data(); dm.setup("fit")
model = hu.instantiate(cfg.model)

def avg_losses(ckpt_path):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(sd, strict=False); model.eval()
    dl = dm.train_dataloader()
    tot = {"invariance": 0.0, "shift_entropy": 0.0, "equivariance": 0.0}; nb = 0
    torch.manual_seed(0)
    with torch.no_grad():
        for x, _ in dl:
            x = dm.transforms(x)                       # ToLogMagnitude (complex->logmag)
            x, xt, n = model.pitch_shift(x)
            xa = model.transforms(x.clone()); xt = model.transforms(xt)
            y = model.encoder(x); ya = model.encoder(xa); yt = model.encoder(xt)
            tot["invariance"]    += model.inv_loss_fn(y, ya).item()
            tot["shift_entropy"] += model.sce_loss_fn(ya, yt, n).item()
            tot["equivariance"]  += model.equiv_loss_fn(ya, yt, n).item()
            nb += 1
    return {k: v / nb for k, v in tot.items()}, nb

s, nb = avg_losses(STOCK)
f, _  = avg_losses(FT)
print(f"averaged over {nb} batches of guitar frames\n")
print(f"{'loss term':14s} {'stock g7':>10s} {'fine-tuned':>11s} {'change':>9s}")
for k in ["shift_entropy", "equivariance", "invariance"]:
    d = f[k] - s[k]; pct = 100 * d / abs(s[k]) if s[k] else 0
    print(f"{k:14s} {s[k]:10.4f} {f[k]:11.4f} {pct:+8.1f}%")
print("\n(shift_entropy is the term weighted 1.0 during this run)")
