"""Stage-1b: every detector, same split, 3 seeds, pooled AND task-macro reported separately.

Writes to `results3/`, deliberately a different directory from the single-seed `results/`, so the two
tables cannot be mistaken for each other.

Selection rule, unchanged from `scripts/get_wandb_metrics.py:199,343`: within each method family take the
configuration with the highest POOLED `falert_early_roc_auc` on **val_seen**, averaged over seeds. No
val_unseen number is consulted at any point. val_unseen is computed once, at the end, for the already
chosen configuration.

Two metrics are kept apart throughout:
    pooled      one ROC over all held-out rollouts at once (SAFE's `..._roc_auc/..._val_unseen`)
    task-macro  the mean of per-task ROCs (SAFE's `..._roc_auc_taskwise/..._val_unseen`)
Pooled mixes four tasks whose failure rates are 42/50, 11/50, 11/50 and 36/50, so a constant per-task
score offset can push it below 0.5 while every per-task ROC is above it. Both are SAFE's own.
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

HERE = Path(__file__).resolve().parent
SAFE_ROOT = Path.home() / "yuna/_ext/safe_official"
X = Path.home() / "yuna/xattn_detector"
for p in (HERE, SAFE_ROOT, X, X.parent / "safe_detector"):
    sys.path.insert(0, str(p))

import wandb  # noqa: E402

import rollouts as R  # noqa: E402
import run as RUN  # noqa: E402
from analyze import clock_scores, head_T_scores  # noqa: E402
from failure_prob.utils.metrics import eval_scores_roc_prc  # noqa: E402

SEEDS = (0, 1, 2)
FAMILIES = {"SAFE-MLP": ("indep", None), "SAFE-LSTM": ("lstm", None),
            "embed-mahala": ("embed", "mahala"), "embed-cosine": ("embed", "cosine"),
            "embed-euclid": ("embed", "euclid"), "embed-pca_kmeans": ("embed", "pca_kmeans"),
            "logpZO": ("logpZO", None)}


def parse_spec(tag):
    out = {}
    for part in str(tag).split("-"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k] = {"True": True, "False": False}.get(v, v)
        if isinstance(out[k], str) and out[k].isdigit():
            out[k] = int(out[k])
    return out


def pick(df_main, df_base, family):
    """Highest mean POOLED falert_early on val_seen. val_unseen is never read here."""
    model, dist = FAMILIES[family]
    if model in ("indep", "lstm"):
        g = (df_main[df_main.model == model]
             .groupby(["agg_hori", "lr", "reg"]).early_seen.mean().reset_index())
        b = g.loc[g.early_seen.idxmax()]
        return b.agg_hori, dict(lr=float(b.lr), lam_reg=float(b.reg)), float(b.early_seen)
    sub = df_base[df_base.model == model]
    if dist is not None:
        sub = sub[sub.spec.str.contains(f"distance={dist}-|distance={dist}$", regex=True)]
    g = sub.groupby(["agg_hori", "spec"]).early_seen.mean().reset_index()
    b = g.loc[g.early_seen.idxmax()]
    return b.agg_hori, dict(spec=parse_spec(b.spec)), float(b.early_seen)


def metrics(splits, scores, name):
    lg = eval_scores_roc_prc(splits, scores, name, time_quantiles=[1.0],
                             plot_auc_curves=False, plot_score_curves=False)
    return dict(
        early_pooled=lg.get(f"falert_early_roc_auc/{name}_val_unseen", np.nan),
        early_macro=lg.get(f"falert_early_roc_auc_taskwise/{name}_val_unseen", np.nan),
        end_pooled=lg.get(f"falert_end_roc_auc/{name}_val_unseen", np.nan),
        end_macro=lg.get(f"falert_end_roc_auc_taskwise/{name}_val_unseen", np.nan),
        seen_pooled=lg.get(f"falert_early_roc_auc/{name}_val_seen", np.nan))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results3"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    wandb.init(mode="disabled")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    df_main = pd.DataFrame([json.loads(l) for l in open(HERE / "results/grid.jsonl") if l.strip()])
    bl = [json.loads(l) for l in open(HERE / "results/grid_baselines.jsonl") if l.strip()]
    df_base = pd.DataFrame([r for r in bl if "error" not in r])
    print(f"SAFE 격자 {len(df_main)} 칸, 베이스라인 격자 {len(df_base)} 칸 "
          f"(실패 {len(bl)-len(df_base)} 칸)\n")

    print("=== 선택 (val_seen pooled falert_early, seed 평균). val_unseen 미사용 ===")
    chosen = {}
    for fam in FAMILIES:
        try:
            agg, kw, vs = pick(df_main, df_base, fam)
        except (ValueError, KeyError):
            print(f"  {fam:18s} 격자에 없음"); continue
        chosen[fam] = (agg, kw)
        desc = kw.get("spec", {k: v for k, v in kw.items()})
        print(f"  {fam:18s} agg_hori={agg:11s} {str(desc):58s} val_seen {vs:.4f}")
    print()

    rows = []
    cache = {}
    for fam, (agg, kw) in chosen.items():
        model = FAMILIES[fam][0]
        if agg not in cache:
            cache[agg] = R.load_rollouts(RUN.DATA, agg, verbose=False)
        rs, id2g = cache[agg]
        for seed in SEEDS:
            spec = kw.get("spec", {})
            lr = kw.get("lr"); reg = kw.get("lam_reg")
            _, splits, sc, _, _ = RUN.run_once(rs, id2g, model, lr, reg, seed, None,
                                               args.device, **spec)
            rows.append(dict(detector=fam, seed=seed, **metrics(splits, sc, fam)))
            if fam == "SAFE-LSTM":    # same splits -> the two reference detectors ride along
                rows.append(dict(detector="Head T (ours)", seed=seed,
                                 **metrics(splits, head_T_scores(splits, seed), "Head T (ours)")))
                rows.append(dict(detector="clock (시계)", seed=seed,
                                 **metrics(splits, clock_scores(splits), "clock (시계)")))
    res = pd.DataFrame(rows)
    res.to_csv(out / "per_seed.csv", index=False)

    print("=== val_unseen, 3 seed 평균 ± 표준편차 ===")
    print(f"  {'탐지기':>20s} {'early pooled':>16s} {'early task-macro':>18s} "
          f"{'end pooled':>14s} {'end task-macro':>16s}")
    agg_tbl = res.groupby("detector").agg(["mean", "std"])
    order = [f for f in list(FAMILIES) + ["Head T (ours)", "clock (시계)"] if f in agg_tbl.index]
    for d in order:
        r = agg_tbl.loc[d]
        f = lambda k: f"{r[(k,'mean')]:.3f}±{r[(k,'std')]:.3f}"
        print(f"  {d:>20s} {f('early_pooled'):>16s} {f('early_macro'):>18s} "
              f"{f('end_pooled'):>14s} {f('end_macro'):>16s}")
    agg_tbl.to_csv(out / "summary_3seed.csv")
    print()

    print("=== seed 는 무엇을 바꾸는가 (SAFE-LSTM, 선택된 설정) ===")
    print("  SAFE 는 split 과 모델 초기화 앞에서 seed_everything(seed) 를 한 번만 부른다 —")
    print("  그래서 한 seed 가 둘 다 움직인다. 아래는 그것을 분해한 것이다.\n")
    agg, kw = chosen["SAFE-LSTM"]
    rs, id2g = cache[agg]
    lr, reg = kw["lr"], kw["lam_reg"]
    modes = {"공식 (분할+초기화 함께)": [(s, None) for s in SEEDS],
             "분할 고정, 초기화만":      [(s, 0) for s in SEEDS],
             "초기화 고정, 분할만":      [(0, s) for s in SEEDS]}
    print(f"  {'설정':>22s} {'val_unseen early pooled':>26s} {'표준편차':>9s}")
    seed_rows = []
    for label, pairs in modes.items():
        vals = []
        for seed, ss in pairs:
            _, splits, sc, _, _ = RUN.run_once(rs, id2g, "lstm", lr, reg, seed, None,
                                               args.device, split_seed=ss)
            v = metrics(splits, sc, "m")["early_pooled"]
            vals.append(v)
            seed_rows.append(dict(mode=label, seed=seed, split_seed=ss, early_pooled=v))
        print(f"  {label:>22s} {np.round(vals,4)!s:>26s} {np.std(vals, ddof=1):9.4f}")
    pd.DataFrame(seed_rows).to_csv(out / "seed_decomposition.csv", index=False)


if __name__ == "__main__":
    main()
