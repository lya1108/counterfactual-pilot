"""(1) 저장된 Ours 점수로 최종 실패 AUROC + CI, 유형별 분해.  (2) latent 의 유형 신호 진단(LOO 평균차 투영, 저장 모델 없음)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import diagnose as D
OUT = D.OUT; rng = np.random.default_rng(0)

def macro_k(df):
    a = [D.auroc(h[h.y == 1].score, h[h.y == 0].score) for _, h in df.groupby("k")]
    a = [x for x in a if np.isfinite(x)]
    return np.mean(a) if a else np.nan

def ci(df, B=1000):
    pe, ne = df[df.y == 1].init.unique(), df[df.y == 0].init.unique()
    a = macro_k(df)
    if len(pe) < 3 or len(ne) < 3 or not np.isfinite(a): return a, np.nan, np.nan, len(pe), len(ne)
    g = {i: x for i, x in df.groupby("init")}
    bs = [macro_k(pd.concat([g[i] for i in list(rng.choice(pe, len(pe))) + list(rng.choice(ne, len(ne)))])) for _ in range(B)]
    return a, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), len(pe), len(ne)

sc = pd.read_csv("figures/curves_val_unseen.csv.gz")
sc = sc[sc.detector == "Head T (suf_mean)"].rename(columns={"call": "k"})
sc["y"] = 1 - sc.success
pg = pd.read_csv(OUT / "types_progress_stage2_A.csv"); te = pd.read_csv(OUT / "types_events_stage2_A.csv")

print("=== [4] 최종 실패 예측: 저장된 Ours 점수, 고정 홀드아웃 4과제 (Ours 가 학습 때 보지 않은 과제) ===")
print("    양성 = 실패로 끝난 에피소드 전부, 음성 = 성공으로 끝난 에피소드 전부. onset 은 쓰지 않는다. 호출 k=1..7 맞춤.")
rows = []
for t, g in sc[(sc.k >= 1) & (sc.k < 8)].groupby("task"):
    a, lo, hi, p, n = ci(g)
    r = dict(task=t, auroc=a, lo=lo, hi=hi, n_fail=p, n_succ=n)
    for k in (1, 3, 5, 7):
        h = g[g.k == k]; r[f"k={k}"] = D.auroc(h[h.y == 1].score, h[h.y == 0].score)
    rows.append(r)
r4 = pd.DataFrame(rows); print(r4.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
tb = [rng.choice(r4.auroc.values, len(r4)).mean() for _ in range(2000)]
print(f"  task-macro {r4.auroc.mean():.4f}  (과제 4개. 과제 재표본 구간 {np.percentile(tb,2.5):.3f}~{np.percentile(tb,97.5):.3f}, 과제 수가 적어 참고만)")
r4.to_csv(OUT / "final_failure_ours.csv", index=False)

print("\n=== [3a] 유형별: Ours 점수가 '그 유형의 실패' 를 성공과 가르는가 (같은 4과제, k=1..7, 사건 판정 20스텝 전 호출만) ===")
d = sc[(sc.k >= 1) & (sc.k < 8)].merge(pg[["task", "init", "stage"]])
rows = []
for st in ("목표물_한번도_못잡음", "잡았다가_놓침", "잡은채_미완료"):
    for t, g in d.groupby("task"):
        x = g[(g.y == 0) | (g.stage == st)]
        a, lo, hi, p, n = ci(x, 400)
        if p >= 3: rows.append(dict(유형=st, task=t, auroc=a, lo=lo, hi=hi, n_pos=p, n_neg=n))
for ty in ("빈손닫힘_30지속", "물체기울어짐_10지속", "관절한계_2회", "비목표접촉_10지속"):
    e = te[te.type == ty][["task", "init", "t"]]
    for t, g in d.merge(e, how="left").groupby("task"):
        x = g[(g.y == 0) | ((g.y == 1) & g.t.notna() & (g.t - g.env_step >= 20))]
        a, lo, hi, p, n = ci(x, 400)
        if p >= 3: rows.append(dict(유형=ty, task=t, auroc=a, lo=lo, hi=hi, n_pos=p, n_neg=n))
r3 = pd.DataFrame(rows); print(r3.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
r3.to_csv(OUT / "types_ours_by_type.csv", index=False)

print("\n=== [3b] latent 자체의 유형 신호: 과제 안 leave-one-out 평균차 투영 (진단용. 저장되는 모델 없음) ===")
print("    특징 = 호출 k 의 suf_mean. 한 에피소드를 빼고 두 집단 평균차 방향을 잡아 뺀 에피소드를 투영한다.")
eps = {(e["task"], e["init"]): e for e in D.index(D.DA)}
def lat(task, init, k):
    z = np.load(eps[(task, init)]["npz"])["suf_mean"]
    return z[k] if len(z) > k else None
def loo(pos, neg):
    X = np.array(pos + neg); y = np.array([1] * len(pos) + [0] * len(neg)); s = np.zeros(len(X))
    for i in range(len(X)):
        m = np.ones(len(X), bool); m[i] = False
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-6; Z = (X - mu) / sd
        w = Z[m & (y == 1)].mean(0) - Z[m & (y == 0)].mean(0); s[i] = Z[i] @ w
    return D.auroc(s[y == 1], s[y == 0])
rows = []
for k in (2, 5):
    for t, g in pg.groupby("task"):
        S = [lat(t, i, k) for i in g[g.fail == 0].init]; S = [x for x in S if x is not None]
        F = {st: [x for x in (lat(t, i, k) for i in g[(g.fail == 1) & (g.stage == st)].init) if x is not None]
             for st in ("목표물_한번도_못잡음", "잡았다가_놓침", "잡은채_미완료")}
        allF = sum(F.values(), [])
        if len(S) >= 4 and len(allF) >= 4: rows.append(dict(k=k, task=t, 비교="실패 전체 vs 성공", auroc=loo(allF, S), n_pos=len(allF), n_neg=len(S)))
        for st, f in F.items():
            if len(S) >= 4 and len(f) >= 4: rows.append(dict(k=k, task=t, 비교=f"{st} vs 성공", auroc=loo(f, S), n_pos=len(f), n_neg=len(S)))
        a, b = F["목표물_한번도_못잡음"], F["잡았다가_놓침"] + F["잡은채_미완료"]
        if len(a) >= 4 and len(b) >= 4: rows.append(dict(k=k, task=t, 비교="못잡음 vs 잡은뒤실패 (실패끼리)", auroc=loo(a, b), n_pos=len(a), n_neg=len(b)))
r = pd.DataFrame(rows); r.to_csv(OUT / "types_latent_loo.csv", index=False)
print(r.pivot_table(index=["비교", "task"], columns="k", values=["auroc", "n_pos", "n_neg"]).round(3).to_string())
print("\n  비교별 과제 평균:"); print(r.groupby(["비교", "k"]).agg(macro=("auroc", "mean"), 과제수=("auroc", "size"), 과반초과=("auroc", lambda x: int((x > 0.5).sum()))).round(3).to_string())
