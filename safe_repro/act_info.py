"""교수님 질문: VLA latent 에 '미래 행동' 정보를 더하면 미래(최종) 실패에 관한 정보가 늘어나는가.
1,000 에피소드(stage2_A+stage3_A), 20-task LOTO, 최종 실패 라벨, 같은 과제·같은 호출 번호 쌍 AUROC.
헤드·최적화는 모든 arm 에서 Ours 와 동일(PI.fit_linear: Linear, 학습분 표준화, 클래스 가중 BCE, Adam 1e-2, wd 1.0, 300 epoch, seed 0).
arm 은 실행 전에 고정했고 고르지 않는다(전부 보고). 출력: results_actinfo/.

'미래 행동' 두 가지 형태
  (가) 정책이 출력한 행동 청크 raw_actions (50, 7 유효 차원; 32 중 나머지는 실행 안 되는 패딩 출력이라 제외)
       A_exec = 실행될 앞 10 스텝(70), A_fut = 실행되지 않는 뒤 40 스텝 계획(280), A_full = 50 스텝(350)
  (나) 행동 전문가 latent 를 위치별로 분리: suf_mean = (10 denoise × 50 위치) 평균 = 0.2·L_exec + 0.8·L_fut.
       L_split = [L_exec, L_fut] (2048) 는 suf_mean 의 정보를 전부 포함하고, 평균으로 섞였던 '미래 위치' latent 를 따로 준다.
대조
  L+A_res : A_full 중 L 로 선형 예측되지 않는 잔차만 추가 (릿지, 학습 과제에서만 적합)
  L+Rand  : 같은 차원(350)의 무작위 잡음 추가 -> 차원 증가만으로 생기는 변화
  clock   : 호출 번호 (같은 호출끼리 비교하므로 0.5)
"""
import os, sys, json
from pathlib import Path
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"): sys.path.insert(0, str(p))
import pre_improve as PI
OUT = HERE / "results_actinfo"; dev = "cuda" if torch.cuda.is_available() else "cpu"; pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

fc = OUT / "features.npz"
if not fc.exists():
    keys, F = [], {n: [] for n in ("suf", "Lex", "Lfu", "act", "y", "ep", "k")}
    e_id = 0
    for src in ("stage2_A", "stage3_A"):
        for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
            if not l.strip(): continue
            j = json.loads(l); z = np.load(HERE / "data" / src / j["npz"]); pv = z["pre_velocity"].astype(np.float32); T = len(pv)
            F["suf"].append(z["suf_mean"].astype(np.float32)); F["Lex"].append(pv[:, :, :10].mean((1, 2))); F["Lfu"].append(pv[:, :, 10:].mean((1, 2)))
            F["act"].append(z["raw_actions"][:, :, :7].astype(np.float32).reshape(T, -1)); F["y"].append(np.full(T, int(not j["success"])))
            F["ep"].append(np.full(T, e_id)); F["k"].append(np.arange(T)); keys.append((f"{j['suite']}/t{j['task']}", j["init"])); e_id += 1
    np.savez(fc, **{n: np.concatenate(v) for n, v in F.items()}, task=np.array([k[0] for k in keys]), init=np.array([k[1] for k in keys]))
Z = np.load(fc); ep = Z["ep"]; task_of_ep = Z["task"]; tk = task_of_ep[ep]; y = Z["y"].astype(np.float32); kk = Z["k"]
suf, Lex, Lfu, act = Z["suf"], Z["Lex"], Z["Lfu"], Z["act"]
print("검증: suf_mean = 0.2*L_exec + 0.8*L_fut 최대오차", float(np.abs(0.2 * Lex + 0.8 * Lfu - suf).max()))
A_exec, A_fut = act[:, :70], act[:, 70:]
noise = np.random.default_rng(123).standard_normal((len(suf), 350)).astype(np.float32)
ARMS = {"L (Ours)": [suf], "A_exec": [A_exec], "A_fut": [A_fut], "A_full": [act], "L+A_exec": [suf, A_exec], "L+A_fut": [suf, A_fut], "L+A_full": [suf, act],
        "L+A_res": "res", "L+Rand": [suf, noise], "L_split": [Lex, Lfu], "L_fut only": [Lfu]}
sc_path = OUT / "scores.csv"
if not sc_path.exists():
    tasks = sorted(set(task_of_ep)); S = {a: np.full(len(y), np.nan) for a in ARMS}; leak = []
    for t in tasks:
        te, tr = tk == t, tk != t; leak.append((t, len(set(tk[tr])), t in set(tk[tr])))
        for a, blocks in ARMS.items():
            if blocks == "res":
                Xl = suf; mu, sd = Xl[tr].mean(0), Xl[tr].std(0) + 1e-6; Zl = (Xl - mu) / sd
                lam = 1.0 * Zl.shape[1]; G = Zl[tr].T @ Zl[tr] + lam * np.eye(Zl.shape[1], dtype=np.float32)
                W = np.linalg.solve(G, Zl[tr].T @ (act[tr] - act[tr].mean(0))); res = act - act[tr].mean(0) - Zl @ W
                X = np.concatenate([suf, res], 1)
            else: X = np.concatenate(blocks, 1)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            net = PI.fit_linear(((X[tr] - mu) / sd).astype(np.float32), y[tr], np.ones(tr.sum(), np.float32), 1.0, 0, dev)
            with torch.no_grad(): S[a][te] = net(torch.from_numpy(((X[te] - mu) / sd).astype(np.float32)).to(dev))[:, 0].cpu().numpy()
        print(t, flush=True)
    L = pd.DataFrame(leak, columns=["뺀과제", "학습과제수", "뺀과제가_학습에"]); L.to_csv(OUT / "leak_check.csv", index=False)
    print(f"[누수 점검] 학습 과제 수 {set(L.학습과제수)}, 뺀 과제가 학습에 {int(L.뺀과제가_학습에.sum())}건")
    D = pd.DataFrame(dict(task=tk, init=Z["init"][ep], ep=ep, k=kk, y=y.astype(int), **S)); D.to_csv(sc_path, index=False)
D = pd.read_csv(sc_path); D["clock"] = D.k.astype(float); arms = list(ARMS) + ["clock"]
old = pd.read_csv(HERE / "results_diag/loto1000_scores.csv"); m = D.merge(old, on=["task", "init", "k"])
print("재현 점검: L (Ours) vs 기존 LOTO 점수 상관", round(np.corrcoef(m["L (Ours)"], m.score)[0, 1], 5), " 최대차", round(float((m["L (Ours)"] - m.score).abs().max()), 5))

# ---- 평가: 같은 과제·같은 호출 번호의 (실패, 성공) 쌍. 에피소드 부트스트랩(과제×라벨 안 재추출, 모든 arm 동일 표본).
K = int(D.k.max()) + 1; tasks = sorted(D.task.unique()); M = {}
for t in tasks:
    g = D[D.task == t]; eps = np.sort(g.ep.unique()); idx = {e: i for i, e in enumerate(eps)}
    A = np.full((len(arms), len(eps), K), np.nan); A[:, [idx[e] for e in g.ep], g.k.values] = g[arms].values.T
    yy = g.groupby("ep").y.first().reindex(eps).values; M[t] = (A, yy)
def auc_mat(P, N):        # P: (arms, p), N: (arms, n) -> 쌍 승률 합, 쌍 수
    w = (P[:, :, None] > N[:, None, :]).sum((1, 2)) + 0.5 * (P[:, :, None] == N[:, None, :]).sum((1, 2)); return w, P.shape[1] * N.shape[1]
def pooled(ks, samp=None, only=None):
    num = np.zeros(len(arms)); den = 0; per = {}
    for t, (A, yy) in M.items():
        if only is not None and t not in only: continue
        pi, ni = np.where(yy == 1)[0], np.where(yy == 0)[0]
        if samp is not None: pi, ni = samp[t]
        if not len(pi) or not len(ni): continue
        tn = np.zeros(len(arms)); td = 0
        for k in ks:
            P, N = A[:, pi, k], A[:, ni, k]; P = P[:, ~np.isnan(P[0])]; N = N[:, ~np.isnan(N[0])]
            if P.shape[1] and N.shape[1]: w, d = auc_mat(P, N); tn += w; td += d
        num += tn; den += td; per[t] = (tn / td if td else np.full(len(arms), np.nan), td)
    return num / den, den, per
rng = np.random.default_rng(0); B = 400
samps = [{t: (rng.choice(np.where(yy == 1)[0], (yy == 1).sum()), rng.choice(np.where(yy == 0)[0], (yy == 0).sum())) for t, (A, yy) in M.items() if (yy == 1).sum() and (yy == 0).sum()} for _ in range(B)]
WIN = {"10~50스텝 (k1~5)": range(1, 6), "60~80스텝 (k6~8)": range(6, 9), "100~150스텝 (k10,12,15)": (10, 12, 15)}
cnt = D[D.k == 0].groupby("task").y.agg(["sum", "size"]); cnt["m"] = np.minimum(cnt["sum"], cnt["size"] - cnt["sum"]); EV = list(cnt[cnt.m >= 10].index)
rows = []
for wn, ks in WIN.items():
    a, n, per = pooled(ks); bs = np.array([pooled(ks, s)[0] for s in samps])
    for i, ar in enumerate(arms):
        d = bs[:, i] - bs[:, 0]; ev = [per[t][0][i] - per[t][0][0] for t in EV if t in per and per[t][1] > 0]
        rows.append(dict(구간=wn, arm=ar, 쌍AUROC=round(a[i], 3), CI=f"[{np.percentile(bs[:,i],2.5):.3f},{np.percentile(bs[:,i],97.5):.3f}]",
                         Ours대비=f"{a[i]-a[0]:+.3f} [{np.percentile(d,2.5):+.3f},{np.percentile(d,97.5):+.3f}]" if i else "",
                         평가가능8과제_향상수=f"{sum(x > 0 for x in ev)}/{len(ev)}" if i else "", 쌍수=n))
R = pd.DataFrame(rows); R.to_csv(OUT / "result_pooled.csv", index=False)
for wn in WIN: print(f"\n===== {wn} (20과제 같은 호출 쌍 합산) ====="); print(R[R.구간 == wn].drop(columns="구간").to_string(index=False))
print("\n===== 평가 가능 8과제, 60~80스텝: 과제별 AUROC =====")
_, _, per = pooled(range(6, 9)); T = pd.DataFrame({t.replace("libero_", ""): dict(zip(arms, np.round(per[t][0], 3))) for t in EV}).T
print(T[["L (Ours)", "L+A_exec", "L+A_fut", "L+A_full", "L+A_res", "L+Rand", "L_split", "L_fut only", "A_full"]].to_string()); T.to_csv(OUT / "result_pertask_60_80.csv")
