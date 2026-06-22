#!/usr/bin/env python3
"""Warm-start fine-tune of PESTO (mir-1k_g7) on guitar clips.

Loads the mir-1k_g7 encoder weights (strict=False: confidence head dropped in
this repo version) and continues the self-supervised objective on our clips.
Architecture overrides match the checkpoint exactly (n_prefilt_layers=3,
kernel=39, n_bins=251, n_bins_in=219, bins_per_semitone=3).
NB: the repo's CQT has no `gamma` (ckpt used gamma=7) — a known input mismatch
the fine-tune has to absorb, most relevant in the low register.
"""
import os, sys, torch

PF = os.path.abspath("pesto-full")
sys.path.insert(0, PF)
os.environ.setdefault("PROJECT_ROOT", os.path.abspath("."))

from hydra import initialize_config_dir, compose
import hydra.utils as hu
from src.utils import register_resolvers
from lightning.pytorch.callbacks import ModelCheckpoint

register_resolvers()

CKPT = os.path.abspath("pesto/pesto/weights/mir-1k_g7.ckpt")
CSV  = os.path.abspath("guitar_train.csv")
OUT  = os.path.abspath("finetune_out")
os.makedirs(OUT, exist_ok=True)

MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", "3"))

overrides = [
    f"data.audio_files={CSV}",
    "data.bins_per_semitone=3",
    "data.n_bins=251",
    "data.center_bins=true",
    "data.gamma=7",
    "data.center=true",
    "data.hop_duration=10.0",
    "data.num_workers=6",
    "data.batch_size=256",
    "model.encoder.n_prefilt_layers=3",
    "model.encoder.prefilt_kernel_size=39",
    "model.encoder.n_bins_in=219",
    "model.encoder.output_dim=384",
    "callbacks=loss_weighting",
    "trainer=cpu",
    f"trainer.max_epochs={MAX_EPOCHS}",
    "trainer.log_every_n_steps=10",
    f"paths.root_dir={os.path.abspath('.')}",
    f"paths.output_dir={OUT}",
]

with initialize_config_dir(config_dir=os.path.join(PF, "configs"), version_base="1.3"):
    cfg = compose(config_name="train", overrides=overrides)

print("Instantiating datamodule + model ...")
dm = hu.instantiate(cfg.data)
model = hu.instantiate(cfg.model)

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
print("WARM-START load_state_dict(strict=False):")
print("  missing   :", list(missing))
print("  unexpected:", list(unexpected))

cbs = [
    hu.instantiate(cfg.callbacks.loss_weighting),
    ModelCheckpoint(dirpath=OUT, save_last=True, save_top_k=1, monitor=None,
                    save_weights_only=False),
]
trainer = hu.instantiate(cfg.trainer, callbacks=cbs, logger=False)

print(f"Starting fine-tune for {MAX_EPOCHS} epochs (CPU) ...")
trainer.fit(model, dm)
print("DONE. checkpoints in", OUT)
