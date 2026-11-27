"""SAFE reproduction, stage 1: official detectors on our pi0.5 / LIBERO rollouts.

PRELIMINARY REPRODUCTION. The denoising axis is pinned to Mean because our stored features already
averaged it (see rollouts.py). The paper's pi0 grid sweeps agg_diff over {First, Last, First&Last} and
never uses Mean, so this is NOT yet a faithful reproduction of the paper's pi0 + LIBERO column.

Everything below that is numerical comes from the official implementation, imported unchanged:

    failure_prob.model.indep.IndepModel      SAFE-MLP   (2 layers, 256, sigmoid, cumulative score, hinge loss)
    failure_prob.model.lstm.LstmModel        SAFE-LSTM  (1 layer, 256, sigmoid, per-step BCE)
    failure_prob.model.base.BaseModel        the training loop, the explicit L2 term, the optimiser
    failure_prob.data.utils.RolloutDataset   padding, class weights (inverse frequency)
    failure_prob.data.utils.split_rollouts_by_seen_unseen   the 60/40 train/val_seen split
    failure_prob.utils.metrics.eval_scores_roc_prc          falert_early / falert_end ROC-AUC
    failure_prob.utils.metrics.eval_functional_conformal    functional CP + balanced acc vs detection time

We wrote only: the loader (rollouts.py), the fixed four-group holdout, and this driver.

One compatibility patch was applied to the clone and recorded in `safe_official_py312.patch`:
`Config.train`'s mutable dataclass default, which Python 3.12 rejects and 3.10 (SAFE's target) allowed.
It changes no numerics.

    conda activate fasi
    python safe_repro/run.py --smoke
    python safe_repro/run.py --grid
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
SAFE_ROOT = Path.home() / "yuna/_ext/safe_official"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SAFE_ROOT))

import wandb  # noqa: E402

import rollouts as R  # noqa: E402
from failure_prob.conf import (Config, PizeroDatasetConfig, IndepModelConfig, LstmModelConfig,  # noqa: E402
                               EmbedModelConfig, LogpZOModelConfig, TrainConfig)
from failure_prob.data.utils import RolloutDataset, split_rollouts_by_seen_unseen  # noqa: E402
from failure_prob.model import get_model  # noqa: E402
from failure_prob.utils.metrics import eval_scores_roc_prc, eval_functional_conformal  # noqa: E402
from failure_prob.utils.random import seed_everything  # noqa: E402
from failure_prob.utils.routines import model_forward_dataloader  # noqa: E402

DATA = [Path.home() / "yuna/xattn_detector/data/cond200",
        Path.home() / "yuna/xattn_detector/data/holdout_ext"]
AGGS = ("First", "Last", "First&Last", "Mean")
LRS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)         # paper Table 10
REGS = (1e-3, 1e-2, 1e-1)                     # paper Table 10
SEEDS = (0, 1, 2)                             # paper: train.seed=0-1-2

# Baseline grids, copied from scripts/batch_training/submit_pi0diff_libero.bash.
# `rnd` is absent on purpose: it reads batch["action_vectors"], the predicted action chunk, which our
# collection never stored. The handcrafted variance baselines need several action samples per call and
# our rollouts draw one, so they are out too. Both gaps close only by re-collecting.
BASELINES = (
    [dict(model="embed", distance=d, topk=k, cumsum=c)
     for d in ("cosine", "euclid") for k in (1, 5, 10) for c in (False, True)]
    + [dict(model="embed", distance="mahala", cumsum=c) for c in (False, True)]
    + [dict(model="embed", distance="pca_kmeans", pca_dim=p, n_clusters=n, cumsum=c)
       for p in (32, 64, 128) for n in (16, 32, 64) for c in (False, True)]
    + [dict(model="logpZO", batch_size=32, forward_chunk_size=512)]
)


MODEL_CFG = {"indep": IndepModelConfig, "lstm": LstmModelConfig,
             "embed": EmbedModelConfig, "logpZO": LogpZOModelConfig}


def make_cfg(model_name, lr, lam_reg, n_epochs, dim, device_cuda=True, **kw):
    """Official dataclass defaults, with only the swept fields overridden."""
    ds = PizeroDatasetConfig(data_path="(ours)", dim_features=dim, dim_action=7,
                             pred_horizon=50, exec_horizon=10, load_to_cuda=device_cuda,
                             unseen_task_ratio=4 / 20, seen_train_ratio=0.6)
    mdl = MODEL_CFG[model_name]()
    if lr is not None:
        mdl.lr = lr
    if lam_reg is not None:
        mdl.lambda_reg = lam_reg
    if n_epochs is not None:
        mdl.n_epochs = n_epochs
    for k, v in kw.items():
        setattr(mdl, k, v)
    cfg = OmegaConf.structured(Config(dataset=ds, model=mdl, train=TrainConfig()))
    cfg.train.exp_name = f"{model_name}-" + "-".join(f"{k}{v}" for k, v in
                                                     dict(lr=lr, reg=lam_reg, **kw).items())
    return cfg


def run_once(all_rollouts, id2group, model_name, lr, lam_reg, seed, n_epochs, device,
             split_seed=None, **kw):
    """One cell. Mirrors failure_prob/train.py's loop.

    `split_seed` is OURS, not SAFE's. SAFE calls `seed_everything(seed)` once, before both the split and
    the model, so one seed moves both at the same time and the two effects cannot be told apart. Leaving
    `split_seed` at None reproduces that exactly; setting it pins the split so the seed moves only the
    model initialisation (and the shuffling inside training).
    """
    seed_everything(seed if split_seed is None else split_seed)
    dim = all_rollouts[0].hidden_states.shape[-1]
    cfg = make_cfg(model_name, lr, lam_reg, n_epochs, dim, device_cuda=(device == "cuda"), **kw)

    seen, unseen = R.seen_unseen_ids(id2group)
    splits = split_rollouts_by_seen_unseen(cfg, all_rollouts, seen, unseen)
    if split_seed is not None:
        seed_everything(seed)

    datasets = {k: RolloutDataset(cfg, v, device=device) for k, v in splits.items()}
    loaders = {k: DataLoader(v, batch_size=cfg.model.batch_size, shuffle=("train" in k),
                             num_workers=0) for k, v in datasets.items()}

    model = get_model(cfg, dim).to(device)
    optimizer, lr_scheduler = model.get_optimizer()   # EmbedModel returns (None, None)
    for _ in range(cfg.model.n_epochs):
        model.train()
        model.train_epoch(optimizer, loaders["train"])
        if lr_scheduler is not None:                  # same guard as failure_prob/train.py:145
            lr_scheduler.step()

    # Score every split, trimmed to each rollout's own length
    model.eval()
    scores_by_split = {}
    for split, loader in loaders.items():
        ld = DataLoader(loader.dataset, batch_size=cfg.model.batch_size, shuffle=False, num_workers=0)
        with torch.no_grad():
            s, vm, _ = model_forward_dataloader(model, ld)
        s = s.detach().cpu().numpy()
        lens = vm.sum(dim=-1).cpu().numpy().astype(int)
        scores_by_split[split] = [s[i, :lens[i]] for i in range(len(lens))]

    logged = eval_scores_roc_prc(splits, scores_by_split, "model", time_quantiles=[1.0],
                                 plot_auc_curves=False, plot_score_curves=False)
    return cfg, splits, scores_by_split, logged, model


def headline(logged, split):
    return (logged.get(f"falert_early_roc_auc/model_{split}", float("nan")),
            logged.get(f"falert_end_roc_auc/model_{split}", float("nan")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="한 칸만 돌려 배선을 확인")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    wandb.init(mode="disabled")
    Path(args.out).mkdir(parents=True, exist_ok=True)

    if args.smoke:
        print("=== 배선 확인 (SAFE-LSTM, agg_hori=Mean, 50 epoch) ===")
        rs, id2g = R.load_rollouts(DATA, "Mean")
        t0 = time.time()
        cfg, splits, sc, logged, _ = run_once(rs, id2g, "lstm", 3e-4, 1e-2, 0,
                                              args.epochs or 50, args.device)
        for k, v in splits.items():
            print(f"  {k:11s} {len(v):4d} 롤아웃  성공 {sum(r.episode_success for r in v):3d}")
        for split in ("train", "val_seen", "val_unseen"):
            e, f = headline(logged, split)
            print(f"  {split:11s} falert_early {e:.4f}   falert_end {f:.4f}")
        print(f"  {time.time()-t0:.1f}s")
        return

    if args.grid:
        rows = []
        for agg in AGGS:
            rs, id2g = R.load_rollouts(DATA, agg)
            for model_name, lr, reg, seed in itertools.product(("indep", "lstm"), LRS, REGS, SEEDS):
                t0 = time.time()
                _, splits, sc, logged, _ = run_once(rs, id2g, model_name, lr, reg, seed,
                                                    args.epochs or 1000, args.device)
                e_s, f_s = headline(logged, "val_seen")
                e_u, f_u = headline(logged, "val_unseen")
                rows.append(dict(agg_hori=agg, model=model_name, lr=lr, reg=reg, seed=seed,
                                 early_seen=e_s, end_seen=f_s, early_unseen=e_u, end_unseen=f_u,
                                 sec=time.time() - t0))
                print(json.dumps(rows[-1]), flush=True)
                with open(Path(args.out) / "grid.jsonl", "a") as fh:
                    fh.write(json.dumps(rows[-1]) + "\n")
        return

    if args.baselines:
        out = Path(args.out) / "grid_baselines.jsonl"
        for agg in AGGS:
            rs, id2g = R.load_rollouts(DATA, agg)
            for spec in BASELINES:
                spec = dict(spec)
                name = spec.pop("model")
                tag = "-".join(f"{k}={v}" for k, v in spec.items())
                for seed in SEEDS:
                    t0 = time.time()
                    try:
                        _, splits, sc, logged, _ = run_once(rs, id2g, name, None, None, seed,
                                                            None, args.device, **spec)
                    except Exception as e:                 # degenerate configs (e.g. topk > n samples)
                        print(json.dumps(dict(agg_hori=agg, model=name, spec=tag, seed=seed,
                                              error=str(e)[:200])), flush=True)
                        continue
                    e_s, f_s = headline(logged, "val_seen")
                    e_u, f_u = headline(logged, "val_unseen")
                    row = dict(agg_hori=agg, model=name, spec=tag, seed=seed,
                               early_seen=e_s, end_seen=f_s, early_unseen=e_u, end_unseen=f_u,
                               early_seen_task=logged.get("falert_early_roc_auc_taskwise/model_val_seen"),
                               early_unseen_task=logged.get("falert_early_roc_auc_taskwise/model_val_unseen"),
                               sec=time.time() - t0)
                    print(json.dumps(row), flush=True)
                    with open(out, "a") as fh:
                        fh.write(json.dumps(row) + "\n")
        return

    ap.error("--smoke / --grid / --baselines 중 하나를 고르세요")


if __name__ == "__main__":
    main()
