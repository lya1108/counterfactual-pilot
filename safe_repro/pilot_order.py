"""후보 상태 순서 고정 (실행 전). pilot_select.py 와 같은 규칙·같은 난수(2026)로 과제를 돌며 뽑기를 30개까지 이어간다.
앞 20개가 results_pilot/selected_states.csv 와 같은지 확인한다. 출력 results_pilot3/candidate_order.csv"""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
R = pd.read_csv(HERE / "results_pilot/trigger_all.csv"); S20 = pd.read_csv(HERE / "results_pilot/selected_states.csv")
rng = np.random.default_rng(2026); trig = R[R.triggered]; pool = {t: list(rng.permutation(g.index.values)) for t, g in trig.groupby("task")}
order = list(rng.permutation(sorted(pool))); sel = []
while len(sel) < 30 and any(pool.values()):
    for t in order:
        if pool[t] and len(sel) < 30: sel.append(pool[t].pop(0))
O = R.loc[sel].reset_index(drop=True); O["rand_pick"] = np.random.default_rng(7).integers(0, 4, len(O))
same = (O.head(20)[["task", "init", "k_trig"]].values == S20[["task", "init", "k_trig"]].values).all()
print("앞 20개 일치:", bool(same), "| 발동 에피소드 총", len(trig), "| 순서 길이", len(O))
print("Random-of-4 선택 앞 20개가 이전과 같음:", bool((O.rand_pick.head(20).values == np.random.default_rng(7).integers(0, 4, 20)).all()))
O.to_csv(HERE / "results_pilot3/candidate_order.csv", index=False); print(O[["task", "init", "k_trig", "first_grasp_result"]].iloc[20:].to_string())
