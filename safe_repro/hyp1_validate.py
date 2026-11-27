"""가설 1 보조 검증: 과제별 CI(에피소드 단위 부트스트랩)와, 무작위 과제 홀드아웃에서의 정규화 변형 재검증.

(1) 같은 과제 CV 의 과제별 CI 를 에피소드 단위 부트스트랩으로 다시. (2) 정규화 변형을
무작위 과제 홀드아웃 중첩 CV 로 검증 -- 고정 홀드아웃 4과제를 건드리지 않는다."""
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/nuri/yuna/safe_repro")
sys.path.insert(0, "/home/nuri/yuna/xattn_detector")
import rollouts2 as R2  # noqa: E402
from hyp1_norm import VARIANTS, eval_variants, raw_scores  # noqa: E402
from hyp2_threshold import DATA, auroc, onsets, pre_auroc_L  # noqa: E402
from improve_early import train_on  # noqa: E402

L = 20
rs, id2g = R2.load_rollouts(DATA, "Mean", "Mean", verbose=False)
ons = onsets(id2g)
onc = {k: v // 10 for k, v in ons.items()}
seen, unseen = R2.seen_unseen_ids(id2g)

print("=== (1) 같은 과제 안 5겹 CV, 과제별 — 에피소드 단위 부트스트랩 CI ===")
print(f"  {'과제':<20s} {'사건전 AUROC':>13s} {'95% CI':>18s}")
res = []
for t in sorted(unseen):
    sub = [r for r in rs if r.task_id == t]
    idx = np.random.default_rng(0).permutation(len(sub))
    per_ep = []           # (episode_id, success, [(k, score)])
    for f in range(5):
        te_i = set(idx[f::5].tolist())
        tr = [sub[j] for j in range(len(sub)) if j not in te_i]
        te = [sub[j] for j in sorted(te_i)]
        net, mu, sd = train_on(tr, onc, "pre", 1.0, "none", "linear", 0, "cuda")
        for r, s in zip(te, raw_scores(net, mu, sd, te, "cuda")):
            o = ons.get((r.task_id, r.episode_idx))
            pts = [(k, s[k]) for k in range(min(8, len(s)))
                   if r.episode_success or (o is not None and o - 10 * k >= L)]
            per_ep.append((bool(r.episode_success), pts))

    def score_of(eps):
        pos, neg = {}, {}
        for suc, pts in eps:
            for k, v in pts:
                (neg if suc else pos).setdefault(k, []).append(v)
        ks = [k for k in sorted(set(pos) & set(neg)) if len(pos[k]) >= 3 and len(neg[k]) >= 3]
        return np.nanmean([auroc(pos[k], neg[k]) for k in ks]) if ks else np.nan

    a = score_of(per_ep)
    rng = np.random.default_rng(1)
    bs = [score_of([per_ep[j] for j in rng.integers(0, len(per_ep), len(per_ep))])
          for _ in range(600)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    res.append(a)
    print(f"  {id2g[t]:<20s} {a:13.3f} {f'[{lo:.3f}, {hi:.3f}]':>18s}")
print(f"  {'task-macro':<20s} {np.nanmean(res):13.3f}")

print("\n=== (2) 정규화 변형, 무작위 4과제 홀드아웃 12회 (고정 홀드아웃 미사용) ===")
tasks = sorted({r.task_id for r in rs})
acc = {v: [] for v in VARIANTS}
for rep in range(12):
    rng = np.random.default_rng(2000 + rep)
    hold = set(rng.choice(tasks, 4, replace=False).tolist())
    tr = [r for r in rs if r.task_id not in hold]
    te = [r for r in rs if r.task_id in hold]
    net, mu, sd = train_on(tr, onc, "all", 1.0, "none", "linear", 0, "cuda")
    e = eval_variants(net, mu, sd, te, ons, "cuda", L=L)
    for v in VARIANTS:
        acc[v].append(e[v]["macro"])
print(f"  {'변형':<12s} {'task-macro':>16s} {'raw 대비':>10s} {'승':>6s} {'부호검정 p':>11s}")
from scipy import stats  # noqa: E402
base = np.array(acc["raw"])
for v in VARIANTS:
    a = np.array(acc[v])
    d = a - base
    w = int((d > 0).sum()); n = int((d != 0).sum())
    p = stats.binomtest(w, n, 0.5).pvalue if n else float("nan")
    print(f"  {v:<12s} {np.nanmean(a):.4f} ± {np.nanstd(a):.4f}   {np.nanmean(d):+10.4f} "
          f"{w:3d}/{n:<3d} {p:11.4f}")
