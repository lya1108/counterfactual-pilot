"""v2(후보 25스텝 실행) vs v1(10스텝) 비교: 상태별 결과 구성, 혼합 비율, 후보0/Random/Oracle 첫 파지 성공률. 학습 없음."""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; rng = np.random.default_rng(0); EX = sys.argv[1] if len(sys.argv) > 1 else "25"
V2 = [json.loads(l) for l in (HERE / f"results_tc_v2/full_e{EX}/states.jsonl").read_text().splitlines() if l.strip()]
V1 = pd.read_csv(HERE / "results_tc_target/candidates.csv")
y2 = {r["order"]: np.array([x.startswith("정상파지") for x in r["result"]], int) for r in V2}
y1 = {o: g.sort_values("cand").y.values for o, g in V1.groupby("order")}; trig = dict(zip(V1.order, V1.trigger))
os_ = sorted(set(y2) & set(y1))
def boot(v): v = np.asarray(v, float); b = rng.choice(v, (5000, len(v))).mean(1); return f"{v.mean():.3f} [{np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f}]"
for nm, Y in (("v1 (10스텝)", y1), (f"v2 ({EX}스텝)", y2)):
    A = np.array([Y[o] for o in os_]); T = np.array([trig[o] for o in os_]); mix = (A.sum(1) > 0) & (A.sum(1) < 8)
    print(f"{nm}: 상태 {len(os_)} | 혼합 {mix.mean():.3f} (트리거 {mix[T].mean():.3f}) | 전부실패 {(A.sum(1) == 0).mean():.3f} 전부성공 {(A.sum(1) == 8).mean():.3f}")
    for lab, m in (("전체", np.ones(len(os_), bool)), ("트리거", T)):
        print(f"   {lab}: 후보0 {boot(A[m, 0])} | Random {boot(A[m].mean(1))} | Oracle {boot(A[m].max(1))}")
r2 = pd.Series([x for r in V2 for x in r["result"]]).value_counts().to_dict(); print("v2 라벨 분포", r2)
print("v2 후보 청크 기존 일치", sum(r["cand_match_stored"] for r in V2), "/", len(V2), "| 재시도", pd.Series([r["tries"] for r in V2]).value_counts().to_dict())
tc = np.array([(c - r["t0"]) for r in V2 for c in r["t_close"] if c is not None]); print(f"v2 첫 닫힘: 후보 실행 구간({EX}스텝) 안 {np.mean(tc < int(EX)):.3f}, 중앙값 {np.median(tc):.0f}")
