"""과제별 표 재계산 (anchor 수를 (에피소드, anchor) 고유 단위로). 헛파지는 첫 시도만, 리드 10~20 스텝."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_types"; sys.argv = [sys.argv[0]]
exec(open(HERE / "type_risk.py").read().split("G = D[(D.type")[0])
D["uid"] = D.task + "#" + D.init.astype(str) + "#" + D.aid.astype(str); rows = []
G = D[(D.type == "grasp") & (D.y >= 0)]; P_ = D[(D.type == "place") & (D.y >= 0)]
for ty, g in (("헛파지(첫 시도)", G[G.first_grasp & G.lb.isin([10, 20])]), ("잘못놓음", P_[P_.lb.isin([10, 20])])):
    for t, h in g.groupby("task"):
        npos, nneg = h[h.y == 1].uid.nunique(), h[h.y == 0].uid.nunique()
        if npos < 5 or nneg < 5: continue
        a, n = pair(h, ["task", "lb"]); lo, hi = boot(h, ["task", "lb"], 200)
        rows.append(dict(유형=ty, task=t.replace("libero_", ""), 실패유형=npos, 정상=nneg, latent헤드=f"{a[1]:.2f} [{lo[1]:.2f},{hi[1]:.2f}]", Ours=f"{a[0]:.2f} [{lo[0]:.2f},{hi[0]:.2f}]", 고유감각=f"{a[2]:.2f}", 물리_진단=f"{a[3]:.2f}", 호출번호=f"{a[4]:.2f}"))
R = pd.DataFrame(rows); print(R.to_string(index=False)); R.to_csv(OUT / "pertask_fixed.csv", index=False)
