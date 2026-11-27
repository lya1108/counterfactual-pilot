"""1,000 에피소드(stage2_A + stage3_A) LOTO 평가. Ours 설정 그대로. 규약: PROTOCOL_stage3.md."""
import os, sys, json
from pathlib import Path
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"): sys.path.insert(0, str(p))
import pre_improve as PI
OUT = HERE / "results_diag"; rng = np.random.default_rng(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
KS = (1, 3, 5, 6, 7, 8, 10, 12, 15)

eps = []
for src in ("stage2_A", "stage3_A"):
    for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
        if not l.strip(): continue
        r = json.loads(l)
        x = np.load(HERE / "data" / src / r["npz"])["suf_mean"].astype(np.float32)
        eps.append(dict(task=f"{r['suite']}/t{r['task']}", init=r["init"], fail=int(not r["success"]), src=src, x=x))
keys = [(e["task"], e["init"]) for e in eps]
assert len(keys) == len(set(keys)) == 1000, "중복 에피소드"
# 기존 360 평가가 쓴 특징(Mean/Mean 칸)과 suf_mean 이 같은지 확인
rs, id2g, _ = PI.load(); nm = id2g if isinstance(next(iter(id2g)), (int, np.integer)) else {v: k for k, v in id2g.items()}
by = {(e["task"], e["init"]): e["x"] for e in eps}
dmax = max(float(np.abs(r.hidden_states.numpy() - by[(nm[r.task_id], r.episode_idx)]).max()) for r in rs[:40])
print(f"[점검] suf_mean vs 기존 Mean/Mean 특징 최대 차이 {dmax:.2e}")

tasks = sorted({e["task"] for e in eps}); rows = []; leak = []
for t in tasks:
    tr = [e for e in eps if e["task"] != t]; te = [e for e in eps if e["task"] == t]
    leak.append((t, len({e["task"] for e in tr}), t in {e["task"] for e in tr}, len(tr), len(te)))
    A = np.concatenate([e["x"] for e in tr]); mu, sd = A.mean(0), A.std(0) + 1e-6
    y = np.concatenate([np.full(len(e["x"]), float(e["fail"]), np.float32) for e in tr])
    net = PI.fit_linear((A - mu) / sd, y, np.ones(len(A), np.float32), 1.0, 0, dev)
    with torch.no_grad():
        for e in te:
            s = net(torch.from_numpy((e["x"] - mu) / sd).to(dev))[:, 0].cpu().numpy()
            rows += [(t, e["init"], k, float(v), e["fail"], e["src"], len(s)) for k, v in enumerate(s)]
L = pd.DataFrame(leak, columns=["뺀과제", "학습과제수", "뺀과제가_학습에", "학습ep", "평가ep"])
print(f"[누수 점검] 학습 과제 수 {set(L.학습과제수)}, 뺀 과제가 학습에 포함된 경우 {int(L.뺀과제가_학습에.sum())}, 학습ep+평가ep {set(L.학습ep + L.평가ep)}")
d = pd.DataFrame(rows, columns=["task", "init", "k", "score", "y", "src", "n_calls"]); d.to_csv(OUT / "loto1000_scores.csv", index=False)

def auc(p, n):
    return ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))
def ci(p, n, B=1000):
    b = [auc(rng.choice(p, len(p)), rng.choice(n, len(n))) for _ in range(B)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)
def pairs(g, B=500):
    P = [(h[h.y == 1].score.values, h[h.y == 0].score.values) for _, h in g.groupby("task")]
    P = [(p, n) for p, n in P if len(p) and len(n)]
    f = lambda Q: sum(auc(p, n) * len(p) * len(n) for p, n in Q) / sum(len(p) * len(n) for p, n in Q)
    b = [f([(rng.choice(p, len(p)), rng.choice(n, len(n))) for p, n in P]) for _ in range(B)]
    return f(P), np.percentile(b, 2.5), np.percentile(b, 97.5), len(P)

cnt = d[d.k == 0].groupby("task").y.agg(fail="sum", n="size"); cnt["succ"] = cnt.n - cnt.fail; cnt["m"] = cnt[["fail", "succ"]].min(1)
EV = list(cnt[cnt.m >= 10].index); WK = list(cnt[(cnt.m >= 3) & (cnt.m < 10)].index); NO = list(cnt[cnt.m < 3].index)
print(f"\n평가 가능 {len(EV)}: {EV}\n약함 {len(WK)}: {WK}\n불가 {len(NO)}: {NO}")
old = pd.read_csv(OUT / "loto_by_call.csv").set_index("호출")
print("\n=== 호출별 (1,000 에피소드 LOTO) ===")
res = []
for k in KS:
    g = d[d.k == k]; a, lo, hi, nt = pairs(g)
    ev = [auc(h[h.y == 1].score.values, h[h.y == 0].score.values) for t, h in g.groupby("task") if t in EV and (h.y == 1).sum() >= 3 and (h.y == 0).sum() >= 3]
    c8 = d[(d.k == k) & (d.n_calls > 8)]; a8 = pairs(c8, 1)[0] if k <= 8 else np.nan
    res.append(dict(스텝=10 * k, 실패=int(g.y.sum()), 성공=int((g.y == 0).sum()), 쌍AUROC=a, lo=lo, hi=hi, 쌍_과제수=nt,
                    과제평균_8=np.mean(ev), 산출과제=len(ev), 과반초과=sum(x > 0.5 for x in ev),
                    쌍_호출8생존만=a8, 기존360_쌍=old.과제안쌍.get(k, np.nan), 기존360_평균=old.macro.get(k, np.nan)))
r = pd.DataFrame(res); pd.set_option("display.width", 250)
print(r.to_string(index=False, float_format=lambda x: f"{x:.3f}")); r.to_csv(OUT / "loto1000_by_call.csv", index=False)

def table(ts, with_ci):
    out = []
    for t in ts:
        row = dict(task=t, 실패=int(cnt.fail[t]), 성공=int(cnt.succ[t]))
        for k in KS:
            h = d[(d.task == t) & (d.k == k)]; p, n = h[h.y == 1].score.values, h[h.y == 0].score.values
            if len(p) < 3 or len(n) < 3: row[f"{10*k}"] = f"— ({len(p)}/{len(n)})"; continue
            a = auc(p, n)
            if with_ci: lo, hi = ci(p, n); row[f"{10*k}"] = f"{a:.2f} [{lo:.2f},{hi:.2f}]" + (f" ({len(p)}/{len(n)})" if len(n) < cnt.succ[t] or len(p) < cnt.fail[t] else "")
            else: row[f"{10*k}"] = f"{a:.2f} ({len(p)}/{len(n)})"
        out.append(row)
    return pd.DataFrame(out)
print("\n=== 평가 가능 8과제: 스텝별 AUROC [95% CI] (괄호는 그 시점에 남은 실패/성공, 전원 생존이면 생략) ===")
e = table(EV, True); print(e.to_string(index=False)); e.to_csv(OUT / "loto1000_evaluable.csv", index=False)
print("\n=== 약함 9과제 (참고용, 구간 생략): AUROC (실패/성공) ===")
w = table(WK, False); print(w.to_string(index=False)); w.to_csv(OUT / "loto1000_weak.csv", index=False)
print("\n=== 불가 3과제: AUROC 계산 안 함 ===")
for t in NO:
    h = d[(d.task == t) & (d.k == 7)]
    print(f"  {t}: 실패 {int(cnt.fail[t])} / 성공 {int(cnt.succ[t])}.  70스텝 점수 중앙값 실패 {h[h.y==1].score.median():+.2f} / 성공 {h[h.y==0].score.median():+.2f}")
print("\n=== 생존: 성공 에피소드 중 그 시점까지 남아 있는 비율 (과제별) ===")
sv = pd.DataFrame({10 * k: d[(d.k == k) & (d.y == 0)].groupby("task").size() / cnt.succ for k in KS}).fillna(0)
print(sv.round(2).to_string())
