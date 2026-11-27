"""최종 실패 예측 확인: Ours 설정 그대로(Mean/Mean suf_mean, 선형, wd=1.0, 모든 호출 라벨), 과제 하나씩 빼고 학습.
모든 점수는 '그 과제를 한 번도 보지 않은' 머리에서 나온다. 방법·하이퍼파라미터 선택 없음."""
import os, sys
from pathlib import Path
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"): sys.path.insert(0, str(p))
import pre_improve as PI, diagnose as D
OUT = D.OUT; rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
rs, id2g, ons = PI.load()
name = id2g if isinstance(next(iter(id2g)), (int, np.integer)) else {v: k for k, v in id2g.items()}
rows = []
for t in sorted({r.task_id for r in rs}):
    tr = [r for r in rs if r.task_id != t]; te = [r for r in rs if r.task_id == t]
    mu, sd = PI.zstats(tr)
    X = np.concatenate([(r.hidden_states.numpy().astype(np.float32) - mu) / sd for r in tr])
    y = np.concatenate([np.full(len(r.hidden_states), 0.0 if r.episode_success else 1.0, np.float32) for r in tr])
    net = PI.fit_linear(X, y, np.ones(len(X), np.float32), 1.0, 0, dev)
    with torch.no_grad():
        for r in te:
            s = net(torch.from_numpy((r.hidden_states.numpy().astype(np.float32) - mu) / sd).to(dev))[:, 0].cpu().numpy()
            for k, v in enumerate(s): rows.append((name[t], r.episode_idx, k, float(v), int(not r.episode_success)))
d = pd.DataFrame(rows, columns=["task", "init", "k", "score", "y"]); d.to_csv(OUT / "loto_scores.csv", index=False)
pg = pd.read_csv(OUT / "types_progress_stage2_A.csv")[["task", "init", "first_hold"]]
d = d.merge(pg); d["nohold"] = (d.first_hold.isna() | (d.first_hold > 10 * d.k)).astype(float)

def strat(g, col):
    """과제 안 (실패, 성공) 쌍에서 실패 점수가 더 높은 비율. 과제를 섞은 쌍은 세지 않는다."""
    num = den = 0.0
    for _, h in g.groupby("task"):
        p, n = h[h.y == 1][col].values, h[h.y == 0][col].values
        if len(p) and len(n):
            c = (p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum(); num += c; den += len(p) * len(n)
    return num / den if den else np.nan, den

def boot(g, col, B=500):
    ids = g[["task", "init", "y"]].drop_duplicates(); out = []
    gi = {k: v for k, v in g.groupby(["task", "init"])}
    for _ in range(B):
        pick = ids.groupby(["task", "y"], group_keys=False).apply(lambda x: x.sample(len(x), replace=True, random_state=int(rng.integers(1e9))))
        out.append(strat(pd.concat([gi[(a, b)] for a, b in zip(pick.task, pick.init)]), col)[0])
    return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)

print("=== 최종 실패 예측, 20과제 전부를 '처음 보는 과제' 로 (과제 하나씩 빼고 학습) ===")
print("  과제안쌍 = 같은 과제의 (실패,성공) 쌍에서 실패 점수가 더 높은 비율. 한쪽이 1개뿐인 과제도 쌍만큼 반영된다.")
print("  macro    = 실패·성공이 각각 3개 이상인 과제의 AUROC 평균")
res = []
for k in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20):
    g = d[d.k == k]
    a, den = strat(g, "score"); lo, hi = boot(g, "score"); c, _ = strat(g, "nohold")
    pt = [(t, D.auroc(h[h.y == 1].score, h[h.y == 0].score)) for t, h in g.groupby("task")]
    pt = [(t, x) for t, x in pt if np.isfinite(x)]
    # 양쪽 다 아직 못 잡은 에피소드끼리만
    q = g[g.nohold == 1]; a2, den2 = strat(q, "score")
    res.append(dict(호출=k, 스텝=10 * k, 실패=int(g.y.sum()), 성공=int((g.y == 0).sum()), 과제안쌍=a, lo=lo, hi=hi, 쌍수=int(den),
                    macro=np.mean([x for _, x in pt]) if pt else np.nan, 과제수=len(pt), 과반초과=sum(x > 0.5 for _, x in pt),
                    대조_미파지=c, Ours_둘다미파지=a2, 쌍수2=int(den2)))
r = pd.DataFrame(res); print(r.to_string(index=False, float_format=lambda x: f"{x:.3f}")); r.to_csv(OUT / "loto_by_call.csv", index=False)
print("\n=== 과제별 AUROC (실패/성공 각 3개 이상인 과제) ===")
rows = []
for t, g in d.groupby("task"):
    row = dict(task=t, 실패=g[g.y == 1].init.nunique(), 성공=g[g.y == 0].init.nunique())
    for k in (1, 3, 5, 7, 10, 15):
        h = g[g.k == k]; row[f"k={k}"] = D.auroc(h[h.y == 1].score, h[h.y == 0].score)
    if any(np.isfinite(v) for kk, v in row.items() if kk.startswith("k=")): rows.append(row)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
