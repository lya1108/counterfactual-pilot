"""results_tc_r3/{phase} 분석. 후보 단위 요약표(반복별 점수, 평균, SD, 반복별 첫 파지 결과) 저장 + 통계 출력. 학습 없음.
첫 파지 성공 = 결과가 '정상파지'로 시작. 후보 성공률 = 3회 반복 중 성공 비율.
"""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; ph = sys.argv[1] if len(sys.argv) > 1 else "full"; D = HERE / "results_tc_r3" / ph
recs = [json.loads(l) for l in (D / "states.jsonl").read_text().splitlines() if l.strip()]
rng = np.random.default_rng(0); HZ = ["+10", "+20", "+30"]
rows = []
for r in recs:
    for s in range(8):
        F = np.array([(f + [np.nan] * 3)[:3] for f in r["fut_score"][s]], float)  # R x 3
        ok = [x.startswith("정상파지") for x in r["result"][s]]
        row = dict(order=r["order"], task=r["task"], init=r["init"], k=r["k"], trigger=r["trigger"], cand=s, score_now=r["cand_score_now"][s],
                   grasp_rate=float(np.mean(ok)), results="|".join(r["result"][s]), success_end_any=any(r["success_end"][s]))
        for h in range(3):
            for q in range(F.shape[0]): row[f"s{HZ[h]}_r{q}"] = F[q, h]
            row[f"s{HZ[h]}_mean"] = np.nanmean(F[:, h]) if np.isfinite(F[:, h]).any() else np.nan
            row[f"s{HZ[h]}_sd"] = np.nanstd(F[:, h]) if np.isfinite(F[:, h]).sum() > 1 else np.nan
        rows.append(row)
C = pd.DataFrame(rows); C.to_csv(D / "candidates_summary.csv", index=False)
print(f"상태 {len(recs)}개, 후보 {len(C)}개 -> {D/'candidates_summary.csv'}")
print(f"점검: 재생 일치 {sum(r['checks']['replay'] for r in recs)}, 후보0 행동 일치 {sum(r['checks']['cand0_action'] for r in recs)}, 복원 정확 {sum(r['checks']['restore_exact'] for r in recs)} / {len(recs)}")
g = C.groupby("order")
def boot(f, keys, n=2000):
    v = [f(k) for k in keys]; v = [x for x in v if x is not None]
    if not v: return np.nan, (np.nan, np.nan), 0
    v = np.array(v, float); b = [np.nanmean(rng.choice(v, len(v))) for _ in range(n)]
    return float(np.nanmean(v)), tuple(np.percentile(b, [2.5, 97.5])), len(v)

print("\n[1] 후보 간 점수 차이 (상태 안, 반복 평균 기준)")
for h in HZ:
    within = g[f"s{h}_mean"].std(ddof=0); between = g[f"s{h}_mean"].mean().std(ddof=0); rngw = g[f"s{h}_mean"].agg(lambda x: x.max() - x.min())
    print(f"  {h}: 상태 안 후보 간 SD 중앙값 {within.median():.4f} (평균 {within.mean():.4f}), 최대-최소 중앙값 {rngw.median():.4f} | 상태 간 SD {between:.4f}")
w0 = g["score_now"].std(ddof=0); print(f"  참고 현재 시점 후보 점수(score_now): 상태 안 SD 중앙값 {w0.median():.4f}, 상태 간 SD {g['score_now'].mean().std(ddof=0):.4f}")

print("\n[2] 반복 잡음 (같은 후보 R=3)")
noisy = [r["order"] for r in recs if not all(all(x) for x in r["rep_same_actions"])]
print(f"  반복 경로가 갈라진 후보가 있는 상태 {len(noisy)}/{len(recs)}; 갈라진 후보 {sum(not all(x) for r in recs for x in r['rep_same_actions'])}/{8*len(recs)}")
for h in HZ:
    sd = C[f"s{h}_sd"]; ratio = (g[f"s{h}_sd"].mean() / g[f"s{h}_mean"].std(ddof=0)).replace([np.inf], np.nan)
    print(f"  {h}: 반복 SD 평균 {sd.mean():.4f}, 95분위 {sd.quantile(.95):.4f}, 최대 {sd.max():.4f} | 상태별 (반복SD/후보간SD) 중앙값 {ratio.median():.3f}, 95분위 {ratio.quantile(.95):.3f}")
cons = (C.grasp_rate.isin([0, 1])).mean(); print(f"  반복 3회 첫 파지 결과(성공/실패) 일치 후보 비율 {cons:.3f} ({int((~C.grasp_rate.isin([0,1])).sum())}개 불일치)")
same_res = np.mean([len(set(x.split("|"))) == 1 for x in C.results]); print(f"  반복 3회 세부 결과 라벨 일치 비율 {same_res:.3f}")

print("\n[3] 후보 다양성")
L2 = np.concatenate([r["pair_L2_first10"] for r in recs]); print(f"  앞 10스텝 위치·회전 L2(후보쌍): 중앙값 {np.median(L2):.3f}, IQR {np.percentile(L2,25):.3f}-{np.percentile(L2,75):.3f}")
pr = []
for r in recs:
    cc = C[C.order == r["order"]].sort_values("cand"); m = cc[f"s+10_mean"].values; gr = cc.grasp_rate.values; i = 0
    for a in range(8):
        for b in range(a + 1, 8): pr.append((r["pair_L2_first10"][i], abs(m[a] - m[b]), abs(gr[a] - gr[b]), r["order"])); i += 1
P = pd.DataFrame(pr, columns=["L2", "dscore10", "dgrasp", "order"])
from scipy.stats import spearmanr
print(f"  궤적 거리 vs +10 점수 차 Spearman {spearmanr(P.L2, P.dscore10, nan_policy='omit')[0]:.3f}; vs 파지 성공률 차 {spearmanr(P.L2, P.dgrasp)[0]:.3f}")
q = pd.qcut(P.L2, 4, labels=["Q1(가까움)", "Q2", "Q3", "Q4(멂)"]); print("  거리 사분위별 파지 결과가 다른 쌍 비율:", {str(k): round(v, 3) for k, v in P.groupby(q, observed=True).dgrasp.apply(lambda x: (x > 0).mean()).items()})
mixed = [o for o, cc in g if cc.grasp_rate.min() < 0.5 <= cc.grasp_rate.max()]
st = g.grasp_rate.agg(lambda x: "전부 성공" if (x >= .5).all() else ("전부 실패" if (x < .5).all() else "혼합"))
print(f"  상태별 후보 결과(다수결): {st.value_counts().to_dict()}  | 트리거 상태 중 혼합 {sum(st[o]=='혼합' for o in st.index if C[C.order==o].trigger.iloc[0])}")

print("\n[4] 미래 Ours 점수 vs 실제 첫 파지 성공")
y = (C.grasp_rate >= .5).astype(int)
from sklearn.metrics import roc_auc_score
for h in HZ + ["now"]:
    col = f"s{h}_mean" if h != "now" else "score_now"; ok = C[col].notna()
    au = roc_auc_score(y[ok], -C[col][ok]) if y[ok].nunique() == 2 else np.nan
    def within(o, col=col):
        cc = C[(C.order == o) & C[col].notna()]; s_ = cc[cc.grasp_rate >= .5][col].values; f_ = cc[cc.grasp_rate < .5][col].values
        if len(s_) == 0 or len(f_) == 0: return None
        return float(np.mean([(a < b) + 0.5 * (a == b) for a in s_ for b in f_]))
    m, ci, n = boot(within, mixed)
    print(f"  {h:>4}: 전체 후보 AUROC(낮은 점수=성공) {au:.3f} | 혼합 상태 안 쌍별 정확도(성공 후보 점수가 더 낮음) {m:.3f} [95% CI {ci[0]:.3f}-{ci[1]:.3f}], 상태 {n}개")
lo = C.groupby("order").apply(lambda cc: cc.loc[cc["s+10_mean"].idxmin(), "grasp_rate"] if cc["s+10_mean"].notna().any() else np.nan, include_groups=False)
print(f"  참고(학습 아님, 사후 점수): 상태마다 +10 점수 최저 후보의 파지 성공률 평균 {lo.mean():.3f} vs 후보 평균 {C.grasp_rate.mean():.3f}, 후보0 {C[C.cand==0].grasp_rate.mean():.3f}, 오라클(하나라도 성공) {(g.grasp_rate.max()>=.5).mean():.3f}")
print(f"  혼합 상태만: 최저점 후보 {lo[mixed].mean():.3f} vs 후보 평균 {C[C.order.isin(mixed)].grasp_rate.mean():.3f}")
tc = np.array([(x - r["t"]) for r in recs for c in r["t_close"] for x in c if x is not None], float)
print(f"  시점 참고: 분기 후 첫 닫힘까지 스텝 중앙값 {np.median(tc) if len(tc) else np.nan:.0f} (닫힘 있는 반복 {len(tc)}/{24*len(recs)}); "
      f"+10/+20/+30 호출 이전에 닫힌 비율 {[round(float((tc < h).mean()), 3) if len(tc) else np.nan for h in (10, 20, 30)]}")
