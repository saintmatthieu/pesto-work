#!/usr/bin/env python3
"""Fast end-to-end check that the gamma=7 CQT flows through training:
compute the (new) HCQT cache, warm-start mir-1k_g7, run ONE training batch and
confirm the losses are finite. No full epochs."""
import os, sys, torch
PF = os.path.abspath("pesto-full"); sys.path.insert(0, PF)
os.environ.setdefault("PROJECT_ROOT", os.path.abspath("."))
from hydra import initialize_config_dir, compose
import hydra.utils as hu
from src.utils import register_resolvers
register_resolvers()

CKPT = os.path.abspath("pesto/pesto/weights/mir-1k_g7.ckpt")
CSV  = os.path.abspath("guitar_train.csv")
overrides = [
    f"data.audio_files={CSV}", "data.bins_per_semitone=3", "data.n_bins=251",
    "data.center_bins=true", "data.gamma=7", "data.center=true",
    "data.hop_duration=10.0", "data.num_workers=0", "data.batch_size=256",
    "model.encoder.n_prefilt_layers=3", "model.encoder.prefilt_kernel_size=39",
    "model.encoder.n_bins_in=219", "model.encoder.output_dim=384",
    "callbacks=loss_weighting", "trainer=cpu",
    f"paths.root_dir={os.path.abspath('.')}", f"paths.output_dir={os.path.abspath('finetune_out')}",
]
with initialize_config_dir(config_dir=os.path.join(PF, "configs"), version_base="1.3"):
    cfg = compose(config_name="train", overrides=overrides)

dm = hu.instantiate(cfg.data); dm.prepare_data(); dm.setup("fit")
print("HCQT frames cached:", dm.train_dataset.inputs.shape)

model = hu.instantiate(cfg.model)
miss, unexp = model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"], strict=False)
print("warm-start missing:", list(miss), "| unexpected:", [u.split('.')[0] for u in unexp])

# one training batch through the real objective
x, _ = next(iter(dm.train_dataloader()))
x = dm.transforms(x)
x, xt, n = model.pitch_shift(x)
xa = model.transforms(x.clone()); xt = model.transforms(xt)
y, ya, yt = model.encoder(x), model.encoder(xa), model.encoder(xt)
inv = model.inv_loss_fn(y, ya); sce = model.sce_loss_fn(ya, yt, n); eq = model.equiv_loss_fn(ya, yt, n)
print(f"one-batch losses  inv={inv.item():.4f}  sce={sce.item():.4f}  equiv={eq.item():.4f}")
print("all finite:", all(torch.isfinite(t) for t in (inv, sce, eq)))
