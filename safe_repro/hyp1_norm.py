"""가설 1: 과제 전이가 병목이다 -- 정규화로 회복되는가, 아니면 결정 경계 자체가 다른가.

변형 (전부 라벨을 쓰지 않는다)
  raw          현재
  self         에피소드 자기 정규화  s(k) - s(0)
  self2        s(k) - median(s[0:2])
  task_z       과제별 점수 z 정규화: 호출 k 에서 그 과제 에피소드들의 평균/표준편차로 표준화 (전이적)
  task_feat_z  과제별 특징 표준화: 학습분할 mu/sd 대신 **대상 과제 자신의** mu/sd 로 입력을 표준화 (전이적)

오프셋 문제인가 결정경계 문제인가 -- 두 갈래로 가른다.
  (a) 논리: task-macro AUROC 는 과제 '안에서' 재므로, 과제마다 같은 아핀 변환을 가하는 `task_z` 는
      과제 안 순서를 바꿀 수 없다. 즉 task_z 의 task-macro 는 raw 와 반드시 같다. 따라서 task-macro 가
      낮다는 것은 그 자체로 '단순 오프셋 문제가 아니다' 라는 뜻이다. 수치로 확인한다.
  (b) 직접 측정: 과제마다 머리를 따로 학습해 가중치 방향의 코사인 유사도를 잰다. 방향이 서로 맞으면
      오프셋 문제, 어긋나면 결정경계 문제다.

선택 규율: 변형은 **학습 16과제 안의 과제 단위 4겹 CV** 로만 고른다. 고정 홀드아웃 4과제는 최종 평가에만.

    conda activate fasi
    python safe_repro/hyp1_norm.py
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
from hyp2_threshold import auroc, onsets, pre_auroc_L  # noqa: E402
from improve_early import features, train_on  # noqa: E402

DATA = HERE / "data/stage2_A"
CELL = ("Mean", "Mean")
L_MAIN = 20
VARIANTS = ("raw", "self", "self2", "task_z", "task_feat_z")


def raw_scores(net, mu, sd, rolls, device, per_task_mu=None):
    out = []
    with torch.no_grad():
        for r in rolls:
            x = features(r, "none")
            m, s = (per_task_mu[r.task_id] if per_task_mu else (mu, sd))
            out.append(net(torch.from_numpy((x - m) / s).float().to(device))[:, 0].cpu().numpy())
    return out


def apply_variant(rolls, sc, kind):
    if kind in ("raw", "task_feat_z"):
        return sc
    if kind == "self":
        return [s - s[0] for s in sc]
    if kind == "self2":
        return [s - np.median(s[:2]) for s in sc]
    if kind == "task_z":
        kmax = max(len(s) for s in sc)
        stat = {}
        for t in {r.task_id for r in rolls}:
            idx = [i for i, r in enumerate(rolls) if r.task_id == t]
            stat[t] = []
            for k in range(kmax):
                v = [sc[i][k] for i in idx if k < len(sc[i])]
                stat[t].append((np.mean(v), np.std(v) + 1e-9) if len(v) > 1 else (0.0, 1.0))
        return [np.array([(s[k] - stat[r.task_id][k][0]) / stat[r.task_id][k][1]
                          for k in range(len(s))]) for r, s in zip(rolls, sc)]
    raise ValueError(kind)


def task_stats(rolls):
    """대상 과제 자신의 특징 평균/표준편차 (라벨 미사용)."""
    out = {}
    for t in {r.task_id for r in rolls}:
        X = np.concatenate([features(r, "none") for r in rolls if r.task_id == t])
        out[t] = (X.mean(0), X.std(0) + 1e-6)
    return out


def eval_variants(net, mu, sd, rolls, ons, device, L=L_MAIN):
    base = raw_scores(net, mu, sd, rolls, device)
    feat = raw_scores(net, mu, sd, rolls, device, per_task_mu=task_stats(rolls))
    out = {}
    for v in VARIANTS:
        sc = feat if v == "task_feat_z" else apply_variant(rolls, base, v)
        p, m = pre_auroc_L(rolls, sc, ons, L)
        out[v] = dict(pooled=p, macro=m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    wandb.init(mode="disabled")

    rs, id2g = R2.load_rollouts(DATA, CELL[0], CELL[1], verbose=False)
    ons = onsets(id2g)
    onc = {k: v // 10 for k, v in ons.items()}
    seen, unseen = R2.seen_unseen_ids(id2g)

    # ---------------- 선택: 학습 16과제 안의 과제 단위 4겹 CV
    print("=== 선택 (학습 16과제 과제단위 4겹 CV, task-macro 사건전 AUROC L=20) ===")
    cv = {v: [] for v in VARIANTS}
    for seed in range(args.seeds):
        order = np.random.default_rng(100 + seed).permutation(sorted(seen))
        folds = [set(order[i::4].tolist()) for i in range(4)]
        for f in folds:
            tr = [r for r in rs if r.task_id in seen and r.task_id not in f]
            te = [r for r in rs if r.task_id in f]
            net, mu, sd = train_on(tr, onc, "all", 1.0, "none", "linear", seed, args.device)
            e = eval_variants(net, mu, sd, te, ons, args.device)
            for v in VARIANTS:
                cv[v].append(e[v]["macro"])
    for v in VARIANTS:
        print(f"  {v:12s} {np.nanmean(cv[v]):.4f} ± {np.nanstd(cv[v]):.4f}")
    best = max(VARIANTS, key=lambda v: np.nanmean(cv[v]))
    print(f"  -> 선택: {best}")

    # ---------------- 최종: 고정 홀드아웃 4과제
    print("\n=== 최종 (고정 홀드아웃 4과제, 3 seed 평균) — 선택에 쓰이지 않았다 ===")
    fin = {v: {"pooled": [], "macro": []} for v in VARIANTS}
    for seed in range(args.seeds):
        seed_everything(seed)
        cfg = RUN.make_cfg("indep", 1e-3, 1e-2, 1, rs[0].hidden_states.shape[-1],
                           device_cuda=(args.device == "cuda"))
        sp = split_rollouts_by_seen_unseen(cfg, rs, seen, unseen)
        net, mu, sd = train_on(sp["train"], onc, "all", 1.0, "none", "linear", seed, args.device)
        e = eval_variants(net, mu, sd, sp["val_unseen"], ons, args.device)
        for v in VARIANTS:
            fin[v]["pooled"].append(e[v]["pooled"]); fin[v]["macro"].append(e[v]["macro"])
    print(f"  {'변형':<12s} {'task-macro':>16s} {'pooled':>16s}")
    for v in VARIANTS:
        print(f"  {v:<12s} {np.nanmean(fin[v]['macro']):.4f} ± {np.nanstd(fin[v]['macro']):.4f}   "
              f"{np.nanmean(fin[v]['pooled']):.4f} ± {np.nanstd(fin[v]['pooled']):.4f}")

    # ---------------- (b) 결정 경계가 과제마다 다른가: 가중치 방향 비교
    print("\n=== 과제별 머리의 가중치 방향 (코사인 유사도) ===")
    W = {}
    for t in sorted({r.task_id for r in rs}):
        sub = [r for r in rs if r.task_id == t]
        if sum(1 for r in sub if not r.episode_success) < 3 or \
           sum(1 for r in sub if r.episode_success) < 3:
            continue
        net, _, _ = train_on(sub, onc, "pre", 1.0, "none", "linear", 0, args.device)
        W[t] = net.weight.detach().cpu().numpy().ravel()
    ts = sorted(W)
    M = np.stack([W[t] / np.linalg.norm(W[t]) for t in ts])
    C = M @ M.T
    iu = np.triu_indices(len(ts), 1)
    print(f"  과제 {len(ts)}개, 쌍 코사인 중앙 {np.median(C[iu]):+.3f}  "
          f"(사분위 {np.percentile(C[iu], 25):+.3f} ~ {np.percentile(C[iu], 75):+.3f}, "
          f"최대 {C[iu].max():+.3f})")
    gnet, _, _ = train_on([r for r in rs if r.task_id in seen], onc, "pre", 1.0, "none",
                          "linear", 0, args.device)
    g = gnet.weight.detach().cpu().numpy().ravel(); g /= np.linalg.norm(g)
    cg = M @ g
    print(f"  학습과제 공통 머리와의 코사인 중앙 {np.median(cg):+.3f} "
          f"(홀드아웃 4과제만: {np.median([cg[i] for i, t in enumerate(ts) if t in unseen]):+.3f})")

    # ---------------- (3) 같은 과제 CV 를 과제별로, 신뢰구간과 함께
    print("\n=== 같은 과제 안 에피소드 단위 5겹 CV — 과제별 (상한이 아니라 참고치) ===")
    print(f"  {'과제':<20s} {'사건전 AUROC':>13s} {'95% CI':>18s} {'실패/성공':>10s}")
    rows = []
    for t in sorted(unseen):
        sub = [r for r in rs if r.task_id == t]
        idx = np.random.default_rng(0).permutation(len(sub))
        pos, neg = [], []
        for f in range(5):
            te_i = set(idx[f::5].tolist())
            tr = [sub[j] for j in range(len(sub)) if j not in te_i]
            te = [sub[j] for j in sorted(te_i)]
            net, mu, sd = train_on(tr, onc, "pre", 1.0, "none", "linear", 0, args.device)
            sc = raw_scores(net, mu, sd, te, args.device)
            for r, s in zip(te, sc):
                for k in range(min(8, len(s))):
                    o = ons.get((r.task_id, r.episode_idx))
                    if r.episode_success:
                        neg.append((k, s[k]))
                    elif o is not None and o - 10 * k >= L_MAIN:
                        pos.append((k, s[k]))
        ks = sorted({k for k, _ in pos} & {k for k, _ in neg})
        per_k = [auroc([v for kk, v in pos if kk == k], [v for kk, v in neg if kk == k])
                 for k in ks]
        a = np.nanmean(per_k)
        rng = np.random.default_rng(0)
        bs = [np.nanmean([auroc(rng.choice([v for kk, v in pos if kk == k],
                                           max(3, sum(1 for kk, _ in pos if kk == k))),
                                rng.choice([v for kk, v in neg if kk == k],
                                           max(3, sum(1 for kk, _ in neg if kk == k))))
                          for k in ks]) for _ in range(500)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        nf = sum(1 for r in sub if not r.episode_success)
        rows.append(dict(task=id2g[t], auroc=a, lo=lo, hi=hi))
        print(f"  {id2g[t]:<20s} {a:13.3f} {f'[{lo:.3f}, {hi:.3f}]':>18s} "
              f"{nf:>5d}/{len(sub) - nf:<4d}")
    print(f"  {'task-macro':<20s} {np.nanmean([r['auroc'] for r in rows]):13.3f}")
    pd.DataFrame(rows).to_csv(HERE / "results_early/hyp1_withintask.csv", index=False)


if __name__ == "__main__":
    main()
