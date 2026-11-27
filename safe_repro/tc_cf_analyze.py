"""Counterfactual Interpolation 분석. Head T 점수 = 기록된 own_scores (상태 과제 T 를 학습에 안 쓴 LOTO 헤드 H_{-T}; 누수 없음).
점수 3종: 실행 직후(혼합 구간 후 첫 비탐침 호출), 파지 이전(첫 닫힘 시작 이전 마지막 호출), 롤아웃 평균(모든 호출).
사전 판정: 파지 이전 또는 실행 직후 점수의 상태 내 쌍별 정확도 >=0.7 & 95% CI 하한 >0.5, 그리고 ρ(α,점수)<0 상태 >=70%."""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
import tc_collect as TC
HERE = Path(__file__).resolve().parent; sub = HERE / "results_cf_interp" / (sys.argv[1] if len(sys.argv) > 1 else "full"); rng = np.random.default_rng(0)
S = TC.build_pool(); R = pd.DataFrame([json.loads(l) for l in (sub / "results.jsonl").read_text().splitlines()])
def scores(r):
    t0 = 10 * int(S.iloc[r.order].k); ct = np.array(r.call_t); pr = np.array(r.probe, bool); sc = np.array(r.own_scores)
    imm = sc[~pr][0] if (~pr).any() else np.nan
    if r.t_close is not None and not np.isnan(r.t_close): m = ct - t0 <= r.t_close
    else: m = pr
    pre = sc[m][-1] if m.any() else np.nan
    return pd.Series(dict(s_imm=imm, s_pre=pre, s_mean=sc.mean() if len(sc) else np.nan))
R = pd.concat([R, R.apply(scores, axis=1)], axis=1); R.to_csv(sub / "analysis_rows.csv", index=False)
A = R[R.alpha != "pi_orig"].copy(); A["a"] = A.alpha.astype(float); E = R[R.alpha == "pi_orig"]
n = A.order.nunique(); print(f"상태 {n}, 롤아웃 {len(R)} | 끝점: π0.5 원본 성공 {int(E.grasp.sum())}/{len(E)}, α=0 성공 {int(A[A.a == 0].grasp.sum())}, α=1 성공 {int(A[A.a == 1].grasp.sum())}/{n}")
print("\n[1] α별 첫 파지 성공률:", {a: round(float(g.grasp.mean()), 2) for a, g in A.groupby("a")})
first = A[A.grasp].groupby("order").a.min(); nonmono = sum(any(g.sort_values("a").grasp.values[i] and not g.sort_values("a").grasp.values[i + 1] for i in range(10)) for _, g in A.groupby("order"))
print(f"  성공이 처음 나오는 α: 중앙 {first.median():.1f}, 분포 {first.value_counts().sort_index().to_dict()} | 성공→실패로 되돌아가는(비단조) 상태 {nonmono}/{n}")
def boot(v): v = np.asarray([x for x in v if np.isfinite(x)]); b = rng.choice(v, (5000, len(v))).mean(1); return v.mean(), *np.percentile(b, [2.5, 97.5]), len(v)
print("\n[2] 점수별 (상태 내) | ρ(α,점수)<0 비율 | 쌍별 정확도(성공 α 점수 < 실패 α 점수) [CI] | 성공 전환점 점수 변화(첫 성공 α − 직전 실패 α) | 결과 고정 시 ρ: 실패 α 끼리 / 성공 α 끼리")
verdict = {}
for k, nm in (("s_imm", "실행 직후"), ("s_pre", "파지 이전"), ("s_mean", "롤아웃 평균")):
    rho, acc, jump, rf, rs = [], [], [], [], []
    for o, g in A.groupby("order"):
        g = g.sort_values("a"); v = g[k].values; y = g.grasp.values; a = g.a.values; ok = np.isfinite(v)
        if ok.sum() > 2: rho.append(spearmanr(a[ok], v[ok])[0])
        s_, f_ = v[y & ok], v[~y & ok]
        if len(s_) and len(f_): acc.append(np.mean((s_[:, None] < f_[None]) + .5 * (s_[:, None] == f_[None])))
        if y.any() and (~y).any():
            i = int(np.argmax(y))
            if i > 0 and np.isfinite(v[i]) and np.isfinite(v[i - 1]): jump.append(v[i] - v[i - 1])
        for msk, lst in ((~y & ok, rf), (y & ok, rs)):
            if msk.sum() > 2: lst.append(spearmanr(a[msk], v[msk])[0])
    m, lo, hi, nn = boot(acc); rho = np.array(rho); fr = float(np.mean(rho < 0))
    verdict[nm] = (m >= 0.7 and lo > 0.5, fr)
    print(f"  {nm:8s} | {fr:.2f} (상태 {len(rho)}, ρ 중앙 {np.median(rho):+.2f}) | {m:.3f} [{lo:.3f}-{hi:.3f}] (상태 {nn}) | 중앙 {np.median(jump):+.3f}, 감소 비율 {np.mean(np.array(jump) < 0):.2f} | {np.nanmedian(rf):+.2f} / {np.nanmedian(rs):+.2f}")
ok_any = any(verdict[k][0] for k in ("실행 직후", "파지 이전")); fr_ok = max(verdict["실행 직후"][1], verdict["파지 이전"][1]) >= 0.7
print(f"\n사전 판정: 쌍별 정확도 기준 {'충족' if ok_any else '미충족'}, ρ<0 ≥70% 기준 {'충족' if fr_ok else '미충족'} -> Head T 타깃 {'적절' if ok_any and fr_ok else '부적절(또는 부분적)'}")
print("\n[3] 기하·충돌 (혼합 구간): 성공 vs 실패 평균")
A["close_xy"] = A.close_rel.apply(lambda v: float(np.linalg.norm(v[:2])) if isinstance(v, list) else np.nan); A["close_z"] = A.close_rel.apply(lambda v: float(v[2]) if isinstance(v, list) else np.nan)
for c in ("close_xy", "close_z", "min_dist", "n_other_contact_steps", "max_tilt", "obj_shift"):
    print(f"  {c:22s} 성공 {A[A.grasp][c].mean():.3f} | 실패 {A[~A.grasp][c].mean():.3f}")
print("  α별 닫힘 시 수평 오차(cm):", {a: round(float(g.close_xy.mean() * 100), 1) for a, g in A.groupby("a")})
print("  α별 점수 평균(상태 평균 제거) 파지 이전:", {a: round(float(v), 3) for a, v in (A.s_pre - A.groupby("order").s_pre.transform("mean")).groupby(A.a).mean().items()})
