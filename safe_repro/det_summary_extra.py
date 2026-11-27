"""보조 수치: (1) 실제 낙하 77건을 '닫는 도중' / '안정 파지 후' 로 나눈 P 감지율  (2) 자발적 재파지까지 걸린 스텝 분포 (30스텝 유예 판단용)."""
import pickle
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_detect"
C = pickle.load(open(OUT / "episodes_cache.pkl", "rb")); TH = pd.read_csv(OUT / "slip_thresholds_drop.csv"); TH = TH[TH.kind == "P"].set_index("eval_task").d
LC = pd.read_csv(OUT / "slip_label_check.csv"); LC = LC[LC.판정 == "손에서 떨어짐"]
def p_alarms(e, d):
    g, op, st = e["g"], e["op"], e["st"]; a = []; dd_ = np.diff(np.r_[0, (g > 0).astype(int), 0])
    for s, en in zip(np.where(dd_ == 1)[0], np.where(dd_ == -1)[0]):
        ts = next((t for t in range(s + 5, en) if t >= 3 and abs(op[t] - op[t - 3]) < 5e-4), None)
        if ts is None or en - ts < 3: continue
        dd = op[ts] - op[ts:en]; m2 = np.maximum.accumulate(np.minimum(dd[1:], dd[:-1])); i = np.searchsorted(m2, d, side="right")
        if i < len(m2): a.append(int(st[ts + 1 + i]))
    return a
rows = []
for r in LC.itertuples():
    al = p_alarms(C[(r.task, r.init)], TH[r.task]); hit = [t - r.r for t in al if r.r - 5 <= t <= r.r + 30]
    rows.append(dict(task=r.task, 시점=("안정 파지 후" if r.범주 == "정상 조건" else "닫는 도중·안정 전"), 감지=bool(hit), 큰닫힘=r.추가닫힘 > .005))
Q = pd.DataFrame(rows); print("실제 낙하 77건, P 감지율"); print(Q.groupby(["시점", "큰닫힘"]).감지.agg(["sum", "size"]).to_string())
R = pd.read_csv(HERE / "results_regrasp/regrasp_episodes.csv")
for g, h in R[R.grp.str[0].isin(["A", "B"])].groupby("grp"):
    x = h.재파지까지; print(f"{g} n={len(x)}: 재파지까지 <=30 {int((x<=30).sum())}, <=50 {int((x<=50).sum())}, <=80 {int((x<=80).sum())}, 중앙 {x.median():.0f}")
