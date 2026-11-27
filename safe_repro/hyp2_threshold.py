"""가설 2: 판별력은 이미 있는데 임계값이 사후 점수에 지배되어 경보가 안 나간다.

지금 임계값은 val_seen 성공의 **에피소드 전체 최댓값** 95분위다. 실패 에피소드의 점수는 사건 이후에
크게 오르므로, 그 최댓값에 맞춘 기준선은 사건 '이전' 구간에서는 아무도 넘지 못한다. 그래서 개입 창
안에서만 산정한 기준선으로 바꾼다.

**AUROC 는 바뀌지 않는다.** 점수가 같고 순서가 같으므로 판별력은 그대로다. 바뀌는 것은 작동점뿐이다.
이 구분을 흐리지 않기 위해 두 지표를 늘 같이 찍는다.

오염 방지
  창 길이 K 는 **train 분할(학습 16과제)** 의 사건 시점 분포에서만 뽑는다.
  임계값은 **val_seen 성공** 에피소드에서만 뽑는다.
  val_unseen 의 사건 시점과 라벨은 평가에만 쓰고 어떤 선택에도 쓰지 않는다.

    conda activate fasi
    python safe_repro/hyp2_threshold.py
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

HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"):
    sys.path.insert(0, str(p))

import wandb  # noqa: E402

import rollouts2 as R2  # noqa: E402
import run as RUN  # noqa: E402
from failure_prob.data.utils import split_rollouts_by_seen_unseen  # noqa: E402
from failure_prob.utils.random import seed_everything  # noqa: E402
from improve_early import features, score_split, train_on  # noqa: E402

DATA = HERE / "data/stage2_A"
FAR = 0.05
LEADS = (10, 20, 30, 50)
OURS = dict(cell=("Mean", "Mean"), scheme="all", wd=1.0, ctx="none", head="linear")


def onsets(id2g):
    g2id = {v: k for k, v in id2g.items()}
    out = {}
    for line in (DATA / "episodes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        o = [v for v in r["condition_onset_step"].values() if v is not None]
        if o:
            out[(g2id[f"{r['suite']}/t{r['task']}"], r["init"])] = min(o)   # env step
    return out


def auroc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if len(p) < 3 or len(n) < 3:
        return np.nan
    r = pd.Series(np.concatenate([p, n])).rank().values
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def pre_auroc_L(rolls, scores, ons, L, kmax=8):
    """호출 k 를 맞춘 사건-이전 AUROC. 양성 = 사건이 아직 L 스텝 이상 남은 실패."""
    pk, mk = [], []
    for k in range(kmax):
        pos, neg, pt, nt = [], [], [], []
        for r, s in zip(rolls, scores):
            if k >= len(s):
                continue
            if r.episode_success:
                neg.append(s[k]); nt.append(r.task_id)
            else:
                o = ons.get((r.task_id, r.episode_idx))
                if o is not None and o - 10 * k >= L:
                    pos.append(s[k]); pt.append(r.task_id)
        if len(pos) < 3 or len(neg) < 3:
            continue
        pos, neg, pt, nt = map(np.asarray, (pos, neg, pt, nt))
        pk.append(auroc(pos, neg))
        mk.append(np.nanmean([auroc(pos[pt == t], neg[nt == t]) for t in np.unique(pt)]))
    return float(np.nanmean(pk)) if pk else np.nan, float(np.nanmean(mk)) if mk else np.nan


def thr_episode_max(rolls, scores, far=FAR):
    """기존 방식: val_seen 성공의 에피소드 전체 최댓값 95분위."""
    v = [s.max() for r, s in zip(rolls, scores) if r.episode_success]
    return float(np.percentile(v, 100 * (1 - far)))


def thr_window(rolls, scores, K, far=FAR):
    """새 방식: 같은 성공 에피소드들의 '개입 창 [0,K) 안 최댓값' 95분위."""
    v = [s[:K].max() for r, s in zip(rolls, scores) if r.episode_success and len(s) > 0]
    return float(np.percentile(v, 100 * (1 - far)))


def operating(rolls, scores, ons, thr, K=None):
    """-> 사건 이전 recall, 창 안 사건 이전 recall, 성공 오경보율, 리드 분포."""
    pre = win = nf = 0
    leads = []
    fa_any = fa_win = ns = 0
    for r, s in zip(rolls, scores):
        hit = np.nonzero(s > thr)[0]
        if r.episode_success:
            ns += 1
            fa_any += int(len(hit) > 0)
            fa_win += int(len(hit) > 0 and hit[0] < (K if K else len(s)))
            continue
        o = ons.get((r.task_id, r.episode_idx))
        if o is None:
            continue
        nf += 1
        if len(hit) and 10 * hit[0] < o:
            pre += 1
            leads.append(o - 10 * int(hit[0]))
            if K is None or hit[0] < K:
                win += 1
    return dict(pre_recall=pre / nf, win_recall=win / nf, n_fail=nf,
                far_any=fa_any / ns, far_win=fa_win / ns,
                lead_med=float(np.median(leads)) if leads else np.nan,
                lead_max=float(np.max(leads)) if leads else np.nan, n_pre=pre)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    wandb.init(mode="disabled")

    gd = pd.DataFrame([json.loads(l) for l in open(HERE / "results2/grid.jsonl") if l.strip()])
    safe_cfg = {}
    for label, model in (("SAFE-LSTM", "lstm"), ("SAFE-MLP", "indep")):
        g = (gd[gd.model == model].groupby(["agg_hori", "agg_diff", "lr", "reg"])
             .early_seen.mean().reset_index())
        b = g.loc[g.early_seen.idxmax()]
        safe_cfg[label] = ((b.agg_hori, b.agg_diff), float(b.lr), float(b.reg))
        print(f"  {label} 공식 선택: {b.agg_hori}/{b.agg_diff} lr={b.lr:g} reg={b.reg:g}")

    cache, rows = {}, []
    for seed in range(args.seeds):
        def get(cell):
            if (cell, seed) not in cache:
                rs, id2g = R2.load_rollouts(DATA, cell[0], cell[1], verbose=False)
                seed_everything(seed)
                dim = rs[0].hidden_states.shape[-1]
                cfg = RUN.make_cfg("indep", 1e-3, 1e-2, 1, dim, device_cuda=(args.device == "cuda"))
                seen, unseen = R2.seen_unseen_ids(id2g)
                sp = split_rollouts_by_seen_unseen(cfg, rs, seen, unseen)
                cache[(cell, seed)] = (rs, id2g, sp, onsets(id2g))
            return cache[(cell, seed)]

        # --- 창 길이 K: train 분할의 사건 시점에서만. val_seen/val_unseen 미사용
        _, _, sp0, ons0 = get(OURS["cell"])
        tr_on = [ons0[(r.task_id, r.episode_idx)] for r in sp0["train"]
                 if not r.episode_success and (r.task_id, r.episode_idx) in ons0]
        K = int(np.ceil(np.median(tr_on) / 10))
        if seed == 0:
            print(f"\n  개입 창 K = {K} 호출 ({K*10} 스텝)  <- train 실패 {len(tr_on)}개 사건 시점 중앙값")

        scored = {}
        _, _, sp, ons = get(OURS["cell"])
        net, mu, sd = train_on(sp["train"], {k: v // 10 for k, v in ons.items()},
                               OURS["scheme"], OURS["wd"], OURS["ctx"], OURS["head"],
                               seed, args.device)
        scored["Ours"] = ({k: score_split(net, mu, sd, v, OURS["ctx"], args.device)
                           for k, v in sp.items()}, sp, ons)
        for label, (cell, lr, reg) in safe_cfg.items():
            rs2, id2g2, sp2, ons2 = get(cell)
            _, spx, scx, _, _ = RUN.run_once(rs2, id2g2, "lstm" if "LSTM" in label else "indep",
                                             lr, reg, seed, None, args.device)
            scored[label] = (scx, spx, ons2)
        scored["clock"] = ({k: [np.arange(len(r.hidden_states), dtype=float) for r in v]
                            for k, v in sp.items()}, sp, ons)

        for name, (sc, spx, onsx) in scored.items():
            t_old = thr_episode_max(spx["val_seen"], sc["val_seen"])
            t_new = thr_window(spx["val_seen"], sc["val_seen"], K)
            pa = {L: pre_auroc_L(spx["val_unseen"], sc["val_unseen"], onsx, L) for L in LEADS}
            for tname, thr in (("기존(에피소드 최댓값)", t_old), ("창 맞춤", t_new)):
                op = operating(spx["val_unseen"], sc["val_unseen"], onsx, thr, K)
                rows.append(dict(detector=name, seed=seed, thr_kind=tname, thr=thr, K=K,
                                 **op, **{f"auroc_L{L}_macro": pa[L][1] for L in LEADS},
                                 **{f"auroc_L{L}_pooled": pa[L][0] for L in LEADS}))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results_early/hyp2.csv", index=False)

    print("\n=== 판별력(AUROC)은 임계값과 무관하다 — 두 행이 같아야 정상 ===")
    chk = df.groupby(["detector", "thr_kind"])[["auroc_L20_macro", "auroc_L20_pooled"]].mean()
    print(chk.round(4).to_string())

    print("\n=== 작동점: 사건 이전 recall @ 5% FAR (val_unseen, 3 seed 평균) ===")
    print(f"  {'탐지기':<10s} {'임계값':<20s} {'사건前recall':>12s} {'창안recall':>11s} "
          f"{'리드중앙':>9s} {'실제FAR(창)':>12s} {'실제FAR(전체)':>13s}")
    for name in ("Ours", "SAFE-LSTM", "SAFE-MLP", "clock"):
        for tname in ("기존(에피소드 최댓값)", "창 맞춤"):
            g = df[(df.detector == name) & (df.thr_kind == tname)]
            if g.empty:
                continue
            print(f"  {name:<10s} {tname:<20s} {g.pre_recall.mean():12.3f} "
                  f"{g.win_recall.mean():11.3f} {g.lead_med.mean():9.1f} "
                  f"{g.far_win.mean():12.3f} {g.far_any.mean():13.3f}")

    print("\n=== 사건 이전 AUROC (리드별, task-macro / pooled) — 임계값과 무관 ===")
    print(f"  {'탐지기':<10s} " + " ".join(f"{'L=' + str(L):>16s}" for L in LEADS))
    for name in ("Ours", "SAFE-LSTM", "SAFE-MLP", "clock"):
        g = df[df.detector == name]
        print(f"  {name:<10s} " + " ".join(
            f"{g[f'auroc_L{L}_macro'].mean():.3f}/{g[f'auroc_L{L}_pooled'].mean():.3f}".rjust(16)
            for L in LEADS))


if __name__ == "__main__":
    main()
