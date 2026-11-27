"""첫 놓음이 '정상 내려놓기' 인지 '놓침' 인지 물체별 목표 술어로 판정. 기존 데이터만. 출력: results_regrasp/release_labels.csv
placed_ok   = 놓은 물체의 목표 술어가, 놓은 뒤 ~ 그 물체를 다시 잡기 전(없으면 종료) 사이에 한 번이라도 참.
              (목표가 2개인 libero_10 에서 첫 물체를 제대로 놓고 두 번째로 넘어간 경우를 '놓침' 에서 빼기 위함)
rehold_same = 놓은 뒤 같은 물체를 다시 3 스텝 연속 잡음.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
E = pd.read_csv(HERE / "results_diag/grasp_episodes.csv"); E = E[E.t_rel.notna()]; meta = {}
for src in ("stage2_A", "stage3_A"):
    for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
        if l.strip(): j = json.loads(l); meta[(f"{j['suite']}/t{j['task']}", j["init"])] = (HERE / "data" / src / j["npz"], j["goal_names"])
rows = []
for r in E.itertuples():
    p, gn = meta[(r.task, r.init)]; z = np.load(p); st = z["step"].astype(int); a = int(np.where(st == int(r.t_rel))[0][0]); names = [str(x) for x in z["object_names"]]; j = names.index(r.obj)
    hj = (z["obj_touch"] & ~z["obj_support"])[:, j]; T = len(st)
    run = (np.convolve(hj[a + 10:].astype(int), np.ones(3, int), "valid") == 3) if T - a - 10 >= 3 else np.zeros(1, bool)
    b = a + 10 + int(np.argmax(run)) if run.any() else None
    own = [i for i, g in enumerate(gn) if r.obj in g.split()]; G = z["goal"]
    ok = bool(G[a:(b if b is not None else T)][:, own].all(1).any()) if own else False
    rows.append(dict(task=r.task, init=r.init, n_goal=len(gn), placed_ok=ok, rehold_same=b is not None, t_rehold=int(st[b]) if b is not None else np.nan, own_goal_end=bool(G[-1, own].all()) if own else False))
R = pd.DataFrame(rows); R.to_csv(HERE / "results_regrasp/release_labels.csv", index=False)
M = E.merge(R, on=["task", "init"]); print(M.groupby(["fail", "stage", "n_goal"]).agg(n=("init", "size"), 정상내려놓기=("placed_ok", "sum"), 같은물체_재파지=("rehold_same", "sum")).to_string())
