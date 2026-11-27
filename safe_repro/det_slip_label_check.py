"""빠짐 라벨 점검: '빠짐' 이후에도 손가락 접촉이 남아 있으면 물체가 다른 면에 받쳐진 것(쥔 채 내려놓음)이지 빠진 것이 아니다.
출력 results_detect/slip_label_check.csv"""
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_detect"
E = pd.read_csv(OUT / "events.csv"); E = E[E.type == "slip"]; Q = pd.read_csv(OUT / "slip_reference_check.csv"); meta = {}
for src in ("stage2_A", "stage3_A"):
    for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
        if l.strip(): j = json.loads(l); meta[(f"{j['suite']}/t{j['task']}", j["init"])] = HERE / "data" / src / j["npz"]
rows = []
for r in E.itertuples():
    z = np.load(meta[(r.task, r.init)]); st = list(z["step"]); i = st.index(r.r); o = [str(x) for x in z["object_names"]].index(r.obj)
    tc, sp = z["obj_touch"][i:i + 10, o], z["obj_support"][i:i + 10, o]
    rows.append(dict(task=r.task, init=r.init, r=r.r, 접촉유지=tc.mean(), 받침=sp.mean(), 판정="쥔 채 받쳐짐(빠짐 아님)" if tc.mean() >= 0.5 else "손에서 떨어짐"))
D = pd.DataFrame(rows).merge(Q[["task", "init", "r", "범주", "추가닫힘"]], on=["task", "init", "r"]); D.to_csv(OUT / "slip_label_check.csv", index=False)
print(D.판정.value_counts().to_string()); print(pd.crosstab(D.범주, D.판정).to_string())
print(pd.crosstab(D.task.str.replace("libero_", ""), D.판정).to_string())
