"""tc_train.py 예측 평가. 지표는 평가 과제 예측(LOTO)을 모아 계산. 시드별 지표 평균±SD + 시드 평균 예측의 상태 단위 부트스트랩 95% CI.
주요: (1) 혼합 상태 안 첫 파지 성공·실패 구분(성공 후보 예측 점수가 더 낮을 확률) (2) 후보 선택 성공률.
보조: MAE/RMSE/Pearson/Spearman, 상태 평균 제거 상관, 상태 안 +k 타깃 쌍별 순위 정확도(|Δy|>=0.01).
Lstate 는 상태 안 예측이 같으므로 쌍별 0.5, 선택은 동점 -> 후보0(=기본 정책)."""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
HERE = Path(__file__).resolve().parent; D = HERE / "results_tc_train"; rng = np.random.default_rng(0); TAU = 0.01

def state_groups(df): return [g.sort_values("cand") for _, g in df.groupby("order")]
def m_pair_target(G, col):
    acc = []
    for g in G:
        y, p = g.target.values, g[col].values; v = []
        for a in range(8):
            for b in range(a + 1, 8):
                d = y[a] - y[b]
                if abs(d) < TAU: continue
                e = p[a] - p[b]; v.append(0.5 if e == 0 else float(np.sign(e) == np.sign(d)))
        if v: acc.append(np.mean(v))
    return np.array(acc)
def grasp_acc_state(g, col):
    s_, f_ = g[g.y_grasp == 1][col].values, g[g.y_grasp == 0][col].values
    if len(s_) == 0 or len(f_) == 0: return None
    return float(np.mean([(a < b) + 0.5 * (a == b) for a in s_ for b in f_]))
def pick(g, col): return int(g.y_grasp.values[int(np.argmin(g[col].values))])
def boot(v, n=5000):
    v = np.asarray(v, float); b = [rng.choice(v, len(v)).mean() for _ in range(n)]; return float(v.mean()), *np.percentile(b, [2.5, 97.5])
def perm_p(G, col, n=5000):
    G = [g for g in G if grasp_acc_state(g, col) is not None]; obs = np.mean([grasp_acc_state(g, col) for g in G]); c = 0
    for _ in range(n):
        c += abs(np.mean([grasp_acc_state(g.assign(y_grasp=rng.permutation(g.y_grasp.values)), col) for g in G]) - .5) >= abs(obs - .5)
    return (c + 1) / (n + 1)

def metrics(df, col="pred"):
    G = state_groups(df); mixed = [g for g in G if 0 < g.y_grasp.sum() < 8]; trig = [g for g in G if g.trigger.iloc[0]]
    y, p = df.target.values, df[col].values; yc = df.target - df.groupby("order").target.transform("mean"); pc = df[col] - df.groupby("order")[col].transform("mean")
    r = dict(MAE=float(np.abs(p - y).mean()), RMSE=float(np.sqrt(((p - y) ** 2).mean())), pearson=pearsonr(p, y)[0], spearman=spearmanr(p, y)[0],
             within_pearson=pearsonr(pc, yc)[0] if pc.std() > 0 else np.nan, pair_target=float(np.mean(m_pair_target(G, col))),
             grasp_pair=float(np.mean([grasp_acc_state(g, col) for g in mixed])),
             sel_all=float(np.mean([pick(g, col) for g in G])), sel_trig=float(np.mean([pick(g, col) for g in trig])), sel_mixed=float(np.mean([pick(g, col) for g in mixed])))
    return r, G, mixed, trig

def summarize(P, label):
    out = {}
    for (cfg, mode), sub in P:
        per_seed = [metrics(s)[0] for _, s in sub.groupby("seed")]
        ms = {k: (np.nanmean([d[k] for d in per_seed]), np.nanstd([d[k] for d in per_seed])) for k in per_seed[0]}
        avg = sub.groupby(["order", "cand"], as_index=False).agg(pred=("pred", "mean"), target=("target", "first"), ours=("ours", "first"), y_grasp=("y_grasp", "first"), trigger=("trigger", "first"))
        _, G, mixed, trig = metrics(avg)
        ci = dict(grasp_pair=boot([grasp_acc_state(g, "pred") for g in mixed]), sel_all=boot([pick(g, "pred") for g in G]), sel_mixed=boot([pick(g, "pred") for g in mixed]),
                  sel_trig=boot([pick(g, "pred") for g in trig]), pair_target=boot(m_pair_target(G, "pred")),
                  d_vs_ours_all=boot([pick(g, "pred") - pick(g, "ours") for g in G]), d_vs_ours_mixed=boot([pick(g, "pred") - pick(g, "ours") for g in mixed]),
                  perm_p=perm_p(mixed, "pred", 2000))
        out[(cfg, mode)] = (ms, ci)
    return out

def refs(P0):
    avg = P0.groupby(["order", "cand"], as_index=False).agg(target=("target", "first"), ours=("ours", "first"), y_grasp=("y_grasp", "first"), trigger=("trigger", "first"))
    avg["pred"] = avg.ours; avg["cand0"] = (avg.cand != 0).astype(float); avg["tgt"] = avg.target; r_ours, G, mixed, trig = metrics(avg, "ours")
    R = {"Baseline(후보0)": {k: boot([pick(g, "cand0") for g in S]) for k, S in (("all", G), ("trig", trig), ("mixed", mixed))},
         "Random": {k: boot([g.y_grasp.mean() for g in S]) for k, S in (("all", G), ("trig", trig), ("mixed", mixed))},
         "Ours(현재 시점)": {k: boot([pick(g, "ours") for g in S]) for k, S in (("all", G), ("trig", trig), ("mixed", mixed))},
         "타깃 오라클(실제 +k 최저)": {k: boot([pick(g, "tgt") for g in S]) for k, S in (("all", G), ("trig", trig), ("mixed", mixed))},
         "Oracle": {k: boot([float(g.y_grasp.max()) for g in S]) for k, S in (("all", G), ("trig", trig), ("mixed", mixed))}}
    gp = {"Ours(현재 시점)": boot([grasp_acc_state(g, "ours") for g in mixed]), "타깃 오라클(실제 +k 최저)": boot([grasp_acc_state(g, "tgt") for g in mixed])}
    return R, gp, r_ours, len(G), len(mixed), len(trig), perm_p(mixed, "ours", 2000), perm_p(mixed, "tgt", 2000)

for tag in ("main", "h2030"):
    P = pd.read_csv(D / tag / "predictions.csv")
    for hz, Ph in P.groupby("horizon"):
        name = {0: "+10", 1: "+20", 2: "+30"}[hz]; print(f"\n================ {tag} 타깃 {name} ================")
        R, gp, r_ours, ns, nm, nt, p_ours, p_tgt = refs(Ph[(Ph.seed == 0) & (Ph.lam == 0)])
        print(f"상태 {ns} (혼합 {nm}, 트리거 {nt})")
        print("기준선 선택 성공률 [95% CI]  (전체 / 트리거 / 혼합)")
        for k, v in R.items(): print(f"  {k:24s} " + " | ".join(f"{v[s][0]:.3f} [{v[s][1]:.2f}-{v[s][2]:.2f}]" for s in ("all", "trig", "mixed")))
        print(f"  Ours 혼합 상태 첫 파지 구분 {gp['Ours(현재 시점)'][0]:.3f} [{gp['Ours(현재 시점)'][1]:.3f}-{gp['Ours(현재 시점)'][2]:.3f}] p={p_ours:.3f} | 타깃 오라클 {gp['타깃 오라클(실제 +k 최저)'][0]:.3f} p={p_tgt:.3f}")
        modes = [((cfg, "선택λ"), g[g.selected]) for cfg, g in Ph.groupby("config", sort=False)] + [((cfg, f"λ={lam:g}"), g[g.lam == lam]) for cfg, gg in Ph.groupby("config", sort=False) for lam, g in gg.groupby("lam")]
        S = summarize(modes, name)
        print("\n설정 | 혼합 첫파지 구분 [CI] p | 선택 전체 [CI] | 트리거 | 혼합 [CI] | Δ vs Ours 전체 [CI] | Δ 혼합 [CI] || 쌍별순위(타깃) | MAE | RMSE | Pearson | 상태내 Pearson   (시드 평균±SD는 별도 파일)")
        for (cfg, mode), (ms, ci) in S.items():
            f = lambda k: f"{ci[k][0]:.3f} [{ci[k][1]:.2f}-{ci[k][2]:.2f}]"
            print(f"  {cfg:11s} {mode:6s} | {f('grasp_pair')} p={ci['perm_p']:.3f} | {f('sel_all')} | {ci['sel_trig'][0]:.3f} | {f('sel_mixed')} | {ci['d_vs_ours_all'][0]:+.3f} [{ci['d_vs_ours_all'][1]:+.2f},{ci['d_vs_ours_all'][2]:+.2f}] | "
                  f"{ci['d_vs_ours_mixed'][0]:+.3f} [{ci['d_vs_ours_mixed'][1]:+.2f},{ci['d_vs_ours_mixed'][2]:+.2f}] || {ms['pair_target'][0]:.3f}±{ms['pair_target'][1]:.3f} | {ms['MAE'][0]:.3f} | {ms['RMSE'][0]:.3f} | {ms['pearson'][0]:.3f} | {ms['within_pearson'][0]:.3f}")
        rows = [dict(tag=tag, horizon=name, config=c, mode=m, **{f"{k}_mean": v[0] for k, v in ms.items()}, **{f"{k}_sd": v[1] for k, v in ms.items()},
                     **{f"{k}_ci": (list(v) if isinstance(v, tuple) else v) for k, v in ci.items()}) for (c, m), (ms, ci) in S.items()]
        pd.DataFrame(rows).to_csv(D / tag / f"metrics_{name}.csv", index=False)
    if tag == "main":
        L = pd.DataFrame(json.load(open(D / tag / "lambda_selection.json"))); print("\n내부 검증 λ 선택 빈도(설정별):"); print(L.groupby("config").chosen_lambda.value_counts().unstack(fill_value=0).to_string())
