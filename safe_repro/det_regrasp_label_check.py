"""재파지 사례 25/32/144 에도 '쥔 채 받쳐짐' 라벨 오류가 있는지 점검. 출력 results_detect/regrasp_label_check.csv"""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_detect"; meta = {}
for src in ("stage2_A", "stage3_A"):
    for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
        if l.strip(): j = json.loads(l); meta[(f"{j['suite']}/t{j['task']}", j["init"])] = HERE / "data" / src / j["npz"]
R = pd.read_csv(HERE / "results_regrasp/regrasp_episodes.csv"); GE = pd.read_csv(HERE / "results_diag/grasp_episodes.csv")[["task", "init", "obj"]]
rows = []
for r in R.merge(GE, on=["task", "init"]).itertuples():
    z = np.load(meta[(r.task, r.init)]); st = list(z["step"]); i = st.index(r.t_rel); o = [str(x) for x in z["object_names"]].index(r.obj)
    rows.append(dict(task=r.task, init=r.init, grp=r.grp, kind=r.kind, 접촉유지=float(z["obj_touch"][i:i + 10, o].mean())))
D = pd.DataFrame(rows); D["판정"] = np.where(D.접촉유지 >= .5, "쥔 채 받쳐짐", "손에서 떨어짐"); D.to_csv(OUT / "regrasp_label_check.csv", index=False)
print(pd.crosstab([D.grp], [D.kind, D.판정]).to_string())
