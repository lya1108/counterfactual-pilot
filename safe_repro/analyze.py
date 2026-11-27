"""Stage-1 results: select on val_seen, report on val_unseen, and put Head T on the same footing.

Selection follows `scripts/get_wandb_metrics.py:199,343` exactly -- the headline metric is
`falert_early_roc_auc` and the argmax is taken over `val_seen`, never over `val_unseen`.

Three things are added that SAFE's own harness does not contain, all clearly ours:

  Head T        our linear per-call head (xattn_detector/failure_heads.py), retrained on SAFE's `train`
                split and scored through SAFE's own metric functions, so the only difference left is the
                detector itself.
  clock         a detector whose score is simply the timestep. It cannot know anything. Under
                `falert_end` it scores whatever episode LENGTH alone is worth; under `falert_early` it is
                pinned near chance by construction. The gap between its two numbers is the size of the
                length leak that `falert_early` removes.
  per-task      SAFE logs `falert_early_roc_auc_taskwise` as well as the pooled figure; both are printed,
                because pooled rewards knowing which task is hard.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
SAFE_ROOT = Path.home() / "yuna/_ext/safe_official"
X = Path.home() / "yuna/xattn_detector"
for p in (HERE, SAFE_ROOT, X, X.parent / "safe_detector"):
    sys.path.insert(0, str(p))

import wandb  # noqa: E402

import rollouts as R  # noqa: E402
import run as RUN  # noqa: E402
from failure_prob.data.utils import RolloutDataset, split_rollouts_by_seen_unseen  # noqa: E402
from failure_prob.utils.metrics import eval_scores_roc_prc, eval_functional_conformal  # noqa: E402
from failure_prob.utils.random import seed_everything  # noqa: E402


def select(df, model):
    """Mean over seeds, then argmax on val_seen. Returns (agg, lr, reg, row)."""
    g = (df[df.model == model]
         .groupby(["agg_hori", "lr", "reg"])[["early_seen", "early_unseen", "end_seen", "end_unseen"]]
         .mean().reset_index())
    best = g.loc[g.early_seen.idxmax()]
    return best, g


def head_T_scores(splits, seed=0):
    """Our Head T, trained on SAFE's `train` split, scored per call. Failure is the positive class."""
    from failure_heads import fit_masked, apply_head
    tr = splits["train"]
    Xtr = np.concatenate([r.hidden_states.numpy() for r in tr])
    ytr = np.concatenate([np.full(r.hidden_states.shape[0], 1.0 - r.episode_success, np.float32)
                          for r in tr])
    h = fit_masked(Xtr, ytr[:, None], np.ones_like(ytr)[:, None], seed=seed)
    return {k: [apply_head(h, r.hidden_states.numpy())[:, 0] for r in v] for k, v in splits.items()}


def clock_scores(splits):
    return {k: [np.arange(r.hidden_states.shape[0], dtype=float) for r in v] for k, v in splits.items()}


def report(name, splits, scores, out_rows):
    logged = eval_scores_roc_prc(splits, scores, name, time_quantiles=[1.0],
                                 plot_auc_curves=False, plot_score_curves=False)
    for split in ("val_seen", "val_unseen"):
        out_rows.append(dict(
            detector=name, split=split,
            falert_early=logged.get(f"falert_early_roc_auc/{name}_{split}", np.nan),
            falert_end=logged.get(f"falert_end_roc_auc/{name}_{split}", np.nan),
            early_taskwise=logged.get(f"falert_early_roc_auc_taskwise/{name}_{split}", np.nan),
            end_taskwise=logged.get(f"falert_end_roc_auc_taskwise/{name}_{split}", np.nan),
            early_prc=logged.get(f"falert_early_prc_auc/{name}_{split}", np.nan)))
    return logged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(HERE / "results/grid.jsonl"))
    ap.add_argument("--alpha", type=float, default=0.2)   # SAFE default train.eval_cp_alpha
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    wandb.init(mode="disabled")

    df = pd.DataFrame([json.loads(l) for l in open(args.grid) if l.strip()])
    print(f"격자 {len(df)} 칸  ({df.agg_hori.nunique()} agg × {df.lr.nunique()} lr × "
          f"{df.reg.nunique()} reg × {df.seed.nunique()} seed × {df.model.nunique()} 모델)\n")

    print("=== 1. val_seen 에서만 고른 최적 설정 (공식 선택 규칙) ===")
    chosen = {}
    for model, label in (("indep", "SAFE-MLP"), ("lstm", "SAFE-LSTM")):
        best, g = select(df, model)
        chosen[model] = best
        print(f"  {label:10s} agg_hori={best.agg_hori:11s} lr={best.lr:<7g} λ_reg={best.reg:<6g}"
              f"  val_seen {best.early_seen:.4f} → val_unseen {best.early_unseen:.4f}")
    print()

    print("=== 2. agg_hori 별 최고 (선택은 여전히 val_seen) ===")
    print(f"  {'모델':>10s} {'agg_hori':>11s} {'val_seen':>9s} {'val_unseen':>11s}")
    for model, label in (("indep", "SAFE-MLP"), ("lstm", "SAFE-LSTM")):
        _, g = select(df, model)
        for agg in RUN.AGGS:
            sub = g[g.agg_hori == agg]
            if len(sub) == 0:
                continue
            b = sub.loc[sub.early_seen.idxmax()]
            print(f"  {label:>10s} {agg:>11s} {b.early_seen:9.4f} {b.early_unseen:11.4f}")
    print()

    rows, cp_tables = [], {}
    for model, label in (("indep", "SAFE-MLP"), ("lstm", "SAFE-LSTM")):
        b = chosen[model]
        rs, id2g = R.load_rollouts(RUN.DATA, b.agg_hori, verbose=False)
        _, splits, sc, logged, _ = RUN.run_once(rs, id2g, model, float(b.lr), float(b.reg),
                                                args.seed, 1000, "cuda")
        report(label, splits, sc, rows)
        d, _ = eval_functional_conformal(splits, sc, label,
                                         calib_split_names=["val_seen"], test_split_names=["val_unseen"])
        cp_tables[label] = pd.DataFrame(d)

        if model == "lstm":   # same split object for the two extra detectors
            report("Head T (ours)", splits, head_T_scores(splits, args.seed), rows)
            report("clock (시계)", splits, clock_scores(splits), rows)
            d2, _ = eval_functional_conformal(splits, head_T_scores(splits, args.seed), "Head T (ours)",
                                              calib_split_names=["val_seen"], test_split_names=["val_unseen"])
            cp_tables["Head T (ours)"] = pd.DataFrame(d2)

    res = pd.DataFrame(rows)
    print("=== 3. 에피소드별 최대 점수 AUROC ===")
    print("  falert_early = s[:task_min_step].max()  (길이 통제)   falert_end = 전체 길이 최대")
    print(f"  {'탐지기':>14s} {'분할':>11s} {'early':>7s} {'end':>7s} {'early(task평균)':>16s} "
          f"{'end(task평균)':>14s} {'early PRC':>10s}")
    for _, r in res.iterrows():
        print(f"  {r.detector:>14s} {r.split:>11s} {r.falert_early:7.4f} {r.falert_end:7.4f} "
              f"{r.early_taskwise:16.4f} {r.end_taskwise:14.4f} {r.early_prc:10.4f}")
    res.to_csv(Path(args.out) / "headline.csv", index=False)
    print()

    print("=== 4. Functional CP — Balanced Accuracy vs 평균 탐지 시간 (val_unseen) ===")
    for label, d in cp_tables.items():
        sub = d[d["time"] == "by earliest stop"]
        print(f"  --- {label} (eval_time='by earliest stop') ---")
        print(f"  {'alpha':>6s} {'평균 탐지시간':>12s} {'TPR':>6s} {'TNR':>6s} {'bal_acc':>8s}")
        for _, r in sub.iterrows():
            print(f"  {r.alpha:6.2f} {r.avg_det_time:12.4f} {r.tpr:6.3f} {r.tnr:6.3f} {r.bal_acc:8.3f}")
        d.to_csv(Path(args.out) / f"cp_{label.replace(' ', '_').replace('(','').replace(')','')}.csv",
                 index=False)
        a = sub[np.isclose(sub.alpha, args.alpha)]
        if len(a):
            print(f"  α={args.alpha}: TNR {a.iloc[0].tnr:.3f} (명목 1−α = {1-args.alpha:.2f})")
        print()


if __name__ == "__main__":
    main()
