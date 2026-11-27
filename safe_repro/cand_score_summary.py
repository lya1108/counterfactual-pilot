"""cand_score.py 결과 집계 (계산만). 출력 results_candscore/summary.txt"""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_candscore"
D = pd.read_csv(OUT / "candidate_scores.csv"); ok = lambda x: str(x).startswith("정상파지")
g = D.groupby("i").score; within = g.std(ddof=0).mean(); rng_ = (g.max() - g.min()); between = g.mean().std(ddof=0)
print(f"상태 {D.i.nunique()}개 x 후보 4. 후보 간 점수 범위(최대-최소): 중앙 {rng_.median():.3f}, 최대 {rng_.max():.3f} | 상태 안 표준편차 평균 {within:.3f} vs 상태 평균 점수의 상태 간 표준편차 {between:.3f}")
pd.set_option("display.width", 220)
for cond in ("res_i", "res_ii"):
    nm = {"res_i": "앞 10스텝만 교체", "res_ii": "후보 시드 유지"}[cond]; P = W = T = 0; rows = []
    for i, h in D.groupby("i"):
        s, f = h[h[cond].map(ok)], h[~h[cond].map(ok)]
        for a in s.score:
            for b in f.score: P += 1; W += (a < b) + 0.5 * (a == b)
        pick = h.loc[h.score.idxmin()]
        rows.append(dict(i=i, task=h.task.iloc[0], 성공후보=len(s), base_ok=ok(h[h.cand == 0][cond].iloc[0]), ours_pick=int(pick.cand), ours_ok=ok(pick[cond]), oracle=len(s) > 0,
                         성공후보_점수=list(np.round(s.score, 3)), 실패후보_점수=list(np.round(f.score, 3))))
    Rr = pd.DataFrame(rows); mixed = Rr[(Rr.성공후보 > 0) & (Rr.성공후보 < 4)]
    print(f"\n[{nm}] 성공·실패가 섞인 상태 {len(mixed)}개, (성공, 실패) 후보 쌍 {P}개 중 성공 후보 점수가 더 낮은 비율 {W/max(P,1):.3f} ({W:.0f}/{P})")
    print(f"  Baseline {int(Rr.base_ok.sum())}/20 | Ours 최저점 선택 Best-of-4 {int(Rr.ours_ok.sum())}/20 | Oracle {int(Rr.oracle.sum())}/20 | Ours 가 기본과 다른 후보를 고른 상태 {int((Rr.ours_pick != 0).sum())}/20")
    print(mixed[["i", "task", "성공후보", "base_ok", "ours_pick", "ours_ok", "성공후보_점수", "실패후보_점수"]].to_string(index=False))
    Rr.to_csv(OUT / f"selection_{cond}.csv", index=False)
