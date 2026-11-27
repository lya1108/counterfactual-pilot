"""호출 시점별 최종 실패 예측과 사건까지의 여유. 학습·수집 없음. 저장된 Ours 점수(stage2_A 고정 홀드아웃 4과제)만 사용."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import diagnose as D
OUT = D.OUT; rng = np.random.default_rng(0)
KS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20)
pd.set_option("display.width", 260)

def severe(ev):
    parts = []
    for c, d in (("C1_grasp_empty_close", 30), ("C4_object_tipped", 10), ("C3_nontarget_contact", 10)):
        e = ev[(ev.cond == c) & (ev.dur >= d)].copy(); e["t"] = e.step + d; parts.append(e)
    e = ev[(ev.cond == "C6_joint_limit") & (ev.nth == 2)].copy(); e["t"] = e.step + 3; parts.append(e)
    return pd.concat(parts).sort_values("t").groupby(["task", "init"]).t.first().rename("t_sev").reset_index()

def auc_ci(p, n, B=400):
    if len(p) < 3 or len(n) < 3: return np.nan, np.nan, np.nan
    a = D.auroc(p, n); bs = [D.auroc(rng.choice(p, len(p)), rng.choice(n, len(n))) for _ in range(B)]
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

sc = pd.read_csv("figures/curves_val_unseen.csv.gz")
sc = sc[sc.detector == "Head T (suf_mean)"].rename(columns={"call": "k"}); sc["y"] = 1 - sc.success
pg = pd.read_csv(OUT / "types_progress_stage2_A.csv")
sv = severe(pd.read_csv(OUT / "target_events_stage2_A.csv"))
d = sc.merge(pg[["task", "init", "stage", "first_hold", "lost", "n_steps"]]).merge(sv, how="left")
d["n_calls"] = d.groupby(["task", "init"]).k.transform("max") + 1
TASKS = sorted(d.task.unique())

print("=== [1,2] 호출별 최종 실패 AUROC [95% CI] (실패/성공 수). '—' = 한쪽이 3개 미만 ===")
rows = []
for t in TASKS:
    for k in KS:
        g = d[(d.task == t) & (d.k == k)]; p, n = g[g.y == 1].score.values, g[g.y == 0].score.values
        a, lo, hi = auc_ci(p, n); rows.append(dict(task=t, k=k, auroc=a, lo=lo, hi=hi, n_fail=len(p), n_succ=len(n)))
r = pd.DataFrame(rows); r.to_csv(OUT / "timing_auroc_by_call.csv", index=False)
r["cell"] = r.apply(lambda x: (f"{x.auroc:.2f}[{x.lo:.2f},{x.hi:.2f}]" if np.isfinite(x.auroc) else "—") + f" ({x.n_fail}/{x.n_succ})", axis=1)
print(r.pivot(index="k", columns="task", values="cell").to_string())
m = r.dropna(subset=["auroc"]).groupby("k").agg(macro=("auroc", "mean"), n_task=("auroc", "size"))
print("\ntask-macro (산출 가능한 과제만):"); print(m.T.round(3).to_string())

print("\n=== [6] 표본 선택 편향 점검 ===")
print("(a) 고정 코호트: 호출 K 까지 살아 있는 에피소드만으로 k<=K 의 AUROC 를 다시 잰다 (집단이 k 에 따라 안 바뀐다)")
rows = []
for t in TASKS:
    g = d[d.task == t]
    for K in (7, 10):
        c = g[g.n_calls > K]
        row = dict(task=t, 코호트=f"호출{K}까지 생존", 실패=c[c.y == 1].init.nunique(), 성공=c[c.y == 0].init.nunique())
        for k in (1, 3, 5, 7, 10):
            if k > K: row[f"k={k}"] = np.nan; continue
            h = c[c.k == k]; row[f"k={k}"] = D.auroc(h[h.y == 1].score, h[h.y == 0].score)
        rows.append(row)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\n(b) 일찍 끝난 성공이 '쉬운 음성' 이었는가: 성공 에피소드의 길이와 호출 3 점수의 순위상관 (양수면 오래 걸린 성공일수록 점수가 높다)")
for t in TASKS:
    h = d[(d.task == t) & (d.y == 0) & (d.k == 3)]
    print(f"   {t:20s} rho={h[['n_calls','score']].corr(method='spearman').iloc[0,1]:+.3f}  성공 길이 4분위 {h.n_calls.quantile(.25):.0f}/{h.n_calls.median():.0f}/{h.n_calls.quantile(.75):.0f} 호출")
print("\n(c) 대조 점수 '아직 목표물을 못 잡았다'(그 시점까지 상태로 판정): Ours 가 이것 이상을 아는가")
rows = []
for t in TASKS:
    for k in (3, 5, 7, 10, 15):
        g = d[(d.task == t) & (d.k == k)].copy()
        g["nohold"] = ((g.first_hold.isna()) | (g.first_hold > g.env_step)).astype(float)
        p, n = g[g.y == 1], g[g.y == 0]
        if len(p) < 3 or len(n) < 3: continue
        # 아직 양쪽 다 못 잡은 에피소드끼리만 비교한 Ours
        q = g[g.nohold == 1]; pp, nn = q[q.y == 1].score, q[q.y == 0].score
        rows.append(dict(task=t, k=k, Ours=D.auroc(p.score, n.score), 못잡음_대조=D.auroc(p.nohold, n.nohold),
                         Ours_둘다미파지=D.auroc(pp, nn) if len(pp) >= 3 and len(nn) >= 3 else np.nan,
                         성공중_미파지=n.nohold.mean(), 실패중_미파지=p.nohold.mean(), n_둘다미파지=f"{len(pp)}/{len(nn)}"))
c = pd.DataFrame(rows); print(c.to_string(index=False, float_format=lambda x: f"{x:.3f}")); c.to_csv(OUT / "timing_grasp_control.csv", index=False)

print("\n=== [3] 유형별 (그 유형의 실패 vs 같은 과제 성공), 호출별 AUROC (실패 수/성공 수) ===")
rows = []
for st in ("목표물_한번도_못잡음", "잡았다가_놓침", "잡은채_미완료"):
    for t in TASKS:
        row = dict(유형=st, task=t); ok = False
        for k in (1, 3, 5, 7, 10, 15):
            g = d[(d.task == t) & (d.k == k)]; p, n = g[(g.y == 1) & (g.stage == st)].score, g[g.y == 0].score
            if len(p) >= 3 and len(n) >= 3: row[f"k={k}"] = f"{D.auroc(p, n):.2f} ({len(p)}/{len(n)})"; ok = True
            else: row[f"k={k}"] = f"— ({len(p)}/{len(n)})"
        if ok: rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== [4] 각 호출 시점에서 사건까지 남은 스텝 (실패 에피소드, 그 사건이 실제로 있고 아직 안 일어난 것만. 중앙값 [n]) ===")
f = d[d.y == 1]
rows = []
for t in TASKS:
    for k in (1, 3, 5, 7, 10, 15):
        g = f[(f.task == t) & (f.k == k)]; row = dict(task=t, k=k, 스텝=10 * k, 생존실패=len(g))
        for nm, col in (("첫파지", "first_hold"), ("놓침", "lost"), ("심각사건", "t_sev")):
            x = (g[col] - g.env_step).dropna(); pre = x[x > 0]
            row[nm + "까지"] = f"{pre.median():.0f} [{len(pre)}]" if len(pre) else "— [0]"
            row[nm + "_이미발생"] = int((x <= 0).sum())
        row["심각사건_없음"] = int(g.t_sev.isna().sum())
        rows.append(row)
e4 = pd.DataFrame(rows); print(e4.to_string(index=False)); e4.to_csv(OUT / "timing_remaining.csv", index=False)

print("\n=== [5] 사건 전 호출만으로 본 AUROC: 실패는 '심각 사건이 20스텝 이상 남았거나 끝까지 없는' 호출만 양성 ===")
rows = []
for t in TASKS:
    row = dict(task=t)
    for k in (3, 5, 7, 10, 15):
        g = d[(d.task == t) & (d.k == k)]
        p = g[(g.y == 1) & (g.t_sev.isna() | (g.t_sev - g.env_step >= 20))].score; n = g[g.y == 0].score
        row[f"k={k}"] = f"{D.auroc(p, n):.2f} ({len(p)}/{len(n)})" if len(p) >= 3 and len(n) >= 3 else f"— ({len(p)}/{len(n)})"
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
