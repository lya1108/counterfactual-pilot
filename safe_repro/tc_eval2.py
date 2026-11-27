"""tc_train2 평가 (+ 기존 Ours, 기존 TC Predictor[Lstate+T], Random, 실제 +10 점수 선택, Oracle).
(A) 절댓값 정확도: absolute 모델 MAE/RMSE/Pearson; residual 모델은 residual MAE(0 예측 기준선 대비)와
    절댓값 복원 MAE(= 같은 fold·시드의 P6 absolute 상태 수준 예측 + residual 예측; 실제 미래 점수 평균 미사용).
(B) 상태 안 +10 순위 정확도(|Δy|>=0.01 쌍), 상태 안 Pearson.  (C) 혼합 상태 첫 파지 구분(성공 후보 예측이 더 낮을 확률), 순열 p.
(D) 선택 성공률(전체/트리거/혼합), Random 대비 차이: 상태 단위 부트스트랩 95% CI + 부호 뒤집기 순열 p, Holm 보정.
사전 지정 주 비교: P6+T|res (λ 내부검증 선택) vs Random.  시드: 지표는 시드별 평균±SD, CI·검정은 시드 평균 예측."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import pearsonr
HERE = Path(__file__).resolve().parent; D = HERE / "results_tc_train2/main"; rng = np.random.default_rng(0); TAU = 0.01; NB = 5000

P = pd.read_csv(D / "predictions.csv"); P = P[P.selected]
old = pd.read_csv(HERE / "results_tc_train/main/predictions.csv"); old = old[old.selected & (old.config == "Lstate+T") & (old.horizon == 0)].assign(config="기존TC(Lstate+T)", kind="abs")
base = P[(P.config == P.config.iloc[0]) & (P.seed == 0)].sort_values(["order", "cand"])
orders = base.order.unique(); S = len(orders)
M = lambda df, col: df.sort_values(["order", "cand"])[col].values.reshape(S, 8)
Y, TG, OU, TRG = M(base, "y_grasp"), M(base, "target"), M(base, "ours"), M(base, "trigger")[:, 0].astype(bool)
mixed = (Y.sum(1) > 0) & (Y.sum(1) < 8)
def pick(Pm): return Y[np.arange(S), np.argmin(Pm, 1)]
def pair_target(Pm):
    a = []
    for s in range(S):
        d = TG[s][:, None] - TG[s][None]; e = Pm[s][:, None] - Pm[s][None]; m = np.triu(np.abs(d) >= TAU, 1)
        if m.any(): a.append(np.mean(np.where(e[m] == 0, .5, (np.sign(e[m]) == np.sign(d[m])).astype(float))))
    return float(np.mean(a))
def grasp_state(Pm, Yv=None):
    Yv = Y if Yv is None else Yv; out = np.full(S, np.nan)
    for s in np.nonzero(mixed)[0]:
        a, b = Pm[s][Yv[s] == 1], Pm[s][Yv[s] == 0]; out[s] = np.mean((a[:, None] < b[None]) + .5 * (a[:, None] == b[None]))
    return out
def boot(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; b = rng.choice(v, (NB, len(v))).mean(1); return v.mean(), *np.percentile(b, [2.5, 97.5])
def perm_grasp(Pm, n=2000):
    obs = np.nanmean(grasp_state(Pm)); c = 0
    for _ in range(n):
        Yp = Y.copy()
        for s in np.nonzero(mixed)[0]: Yp[s] = rng.permutation(Yp[s])
        c += abs(np.nanmean(grasp_state(Pm, Yp)) - .5) >= abs(obs - .5)
    return (c + 1) / (n + 1)
def signflip(d, n=20000):
    d = np.asarray(d, float); obs = abs(d.mean()); f = rng.choice([-1, 1], (n, len(d))); return (np.sum(np.abs((f * d).mean(1)) >= obs) + 1) / (n + 1)
def wpearson(Pm): a, b = (Pm - Pm.mean(1, keepdims=True)).ravel(), (TG - TG.mean(1, keepdims=True)).ravel(); return pearsonr(a, b)[0] if a.std() > 0 else np.nan

models = {}
for cfg, g in pd.concat([P, old]).groupby("config", sort=False):
    models[cfg] = dict(kind=g.kind.iloc[0], seeds={sd: M(gs, "pred") for sd, gs in g.groupby("seed")})
P6abs = models["P6"]["seeds"]
rand = Y.mean(1)
refs = {"기본정책(후보0)": Y[:, 0].astype(float), "Random": rand, "Ours(현재 시점)": pick(OU).astype(float), "실제 +10 점수 선택": pick(TG).astype(float), "Oracle": Y.max(1).astype(float)}
print(f"상태 {S} (혼합 {mixed.sum()}, 트리거 {TRG.sum()})\n\n[기준선] 선택 성공률 (전체 / 트리거 / 혼합) | Random 대비 차 [CI] p")
for k, v in refs.items():
    d = v - rand; m, lo, hi = boot(d)
    print(f"  {k:16s} {v.mean():.3f} / {v[TRG].mean():.3f} / {v[mixed].mean():.3f} | {m:+.3f} [{lo:+.3f},{hi:+.3f}] p={signflip(d) if k != 'Random' else 1:.4f}")
for k, Pm in (("Ours(현재 시점)", OU), ("실제 +10 점수 선택", TG)):
    gm = boot(grasp_state(Pm)); print(f"  {k} 혼합 첫파지 구분 {gm[0]:.3f} [{gm[1]:.3f}-{gm[2]:.3f}] p={perm_grasp(Pm):.4f}")

rows = []; tests = {}
print("\n[(A) 절댓값] 설정 | MAE RMSE Pearson (abs) 또는 residual MAE (0기준선) / 복원 MAE")
zero_res = np.abs(TG - TG.mean(1, keepdims=True)).mean()
for cfg, m in models.items():
    sd = m["seeds"]
    if m["kind"] == "abs":
        mae = [np.abs(Pm - TG).mean() for Pm in sd.values()]; rmse = [np.sqrt(((Pm - TG) ** 2).mean()) for Pm in sd.values()]; pr = [pearsonr(Pm.ravel(), TG.ravel())[0] for Pm in sd.values()]
        print(f"  {cfg:16s} MAE {np.mean(mae):.3f}±{np.std(mae):.3f}  RMSE {np.mean(rmse):.3f}  Pearson {np.mean(pr):.3f}")
        rows.append(dict(config=cfg, MAE=np.mean(mae), MAE_sd=np.std(mae), RMSE=np.mean(rmse), Pearson=np.mean(pr)))
    else:
        rm = [np.abs(Pm - (TG - TG.mean(1, keepdims=True))).mean() for Pm in sd.values()]
        rec = [np.abs(P6abs[s].mean(1, keepdims=True) + sd[s] - TG).mean() for s in sd]
        print(f"  {cfg:16s} residual MAE {np.mean(rm):.4f}±{np.std(rm):.4f} (0 예측 {zero_res:.4f}) | 복원 MAE {np.mean(rec):.3f}±{np.std(rec):.3f}")
        rows.append(dict(config=cfg, resMAE=np.mean(rm), resMAE_sd=np.std(rm), resMAE_zero=zero_res, recMAE=np.mean(rec), recMAE_sd=np.std(rec)))
print(f"  참고: P6 상태 수준 예측만으로 복원 MAE {np.mean([np.abs(P6abs[s].mean(1, keepdims=True) - TG).mean() for s in P6abs]):.3f}")

print("\n[(B)(C)(D) 후보 구분·선택] 설정 | 상태안 +10 순위 | 상태안 Pearson | 혼합 첫파지 구분 [CI] p | 선택 전체 / 트리거 / 혼합 | Random 대비 전체 [CI] p | 혼합 [CI] p | Ours 대비 전체 [CI]")
for cfg, m in models.items():
    sd = m["seeds"]; pt = [pair_target(Pm) for Pm in sd.values()]; wp = [wpearson(Pm) for Pm in sd.values()]
    avg = np.mean(list(sd.values()), 0); g = boot(grasp_state(avg)); pg = perm_grasp(avg); v = pick(avg).astype(float)
    dA = v - rand; dM = (v - rand)[mixed]; dO = v - refs["Ours(현재 시점)"]; a, b, c = boot(dA), boot(dM), boot(dO); pA, pM = signflip(dA), signflip(dM); tests[cfg] = pA
    print(f"  {cfg:16s} {np.mean(pt):.3f}±{np.std(pt):.3f} | {np.nanmean(wp):+.3f} | {g[0]:.3f} [{g[1]:.2f}-{g[2]:.2f}] p={pg:.3f} | {v.mean():.3f} / {v[TRG].mean():.3f} / {v[mixed].mean():.3f} | "
          f"{a[0]:+.3f} [{a[1]:+.3f},{a[2]:+.3f}] p={pA:.4f} | {b[0]:+.3f} [{b[1]:+.2f},{b[2]:+.2f}] p={pM:.4f} | {c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}]")
    rows.append(dict(config=cfg, pair_target=np.mean(pt), pair_target_sd=np.std(pt), within_pearson=np.nanmean(wp), grasp=g[0], grasp_lo=g[1], grasp_hi=g[2], grasp_p=pg,
                     sel_all=v.mean(), sel_trig=v[TRG].mean(), sel_mixed=v[mixed].mean(), d_rand_all=a[0], d_rand_all_lo=a[1], d_rand_all_hi=a[2], p_rand_all=pA,
                     d_rand_mixed=b[0], d_rand_mixed_lo=b[1], d_rand_mixed_hi=b[2], p_rand_mixed=pM, d_ours_all=c[0], d_ours_lo=c[1], d_ours_hi=c[2]))
ks = sorted(tests, key=tests.get); holm = {}; mx = 0
for i, k in enumerate(ks): mx = max(mx, min(1, (len(ks) - i) * tests[k])); holm[k] = mx
print("\nRandom 대비(전체) p Holm 보정:", {k: round(v, 4) for k, v in holm.items()})
import json
L = pd.DataFrame(json.load(open(D / "lambda_selection.json"))); print("\nλ 선택 빈도:"); print(L.groupby("config").chosen_lambda.value_counts().unstack(fill_value=0).to_string())
pd.DataFrame(rows).groupby("config", sort=False).first().to_csv(D / "metrics.csv")
