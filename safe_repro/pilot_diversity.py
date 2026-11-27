"""STEP 1 보조(정적 분석, GPU 없음): 저장된 stage2_B 의 호출당 10 샘플 행동(actions_sampled)으로
'같은 관측에서 노이즈 시드만 바꾼 후보'의 다양성을 첫 파지 직전 호출에서 잰다. 출력 results_pilot/diversity_stage2B.csv
stage2_B 는 같은 관측에 노이즈 10개를 한 배치로 넣어 만든 것 (collect_safe.py 모드 B). 실행은 샘플 0.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; DB = HERE / "data/stage2_B"; OUT = HERE / "results_pilot"
rows = []
for l in (DB / "episodes.jsonl").read_text().splitlines():
    if not l.strip(): continue
    j = json.loads(l); z = np.load(DB / j["npz"]); AS = z["actions_sampled"]; cs = z["call_step"]; n = len(z["step"])
    g0 = np.concatenate([AS[k, 0, :10, 6] for k in range(len(AS))])[:n]
    on = [i for i in range(1, n) if g0[i] > 0 and g0[i - 1] <= 0]
    if not on: continue
    t = on[0]; kd = int(np.searchsorted(cs, t, side="right")) - 1           # 닫힘을 실행한 호출(결정 호출)
    H = z["obj_touch"] & ~z["obj_support"]; held = any(H[u:u + 3].all(0).any() for u in range(t, min(t + 40, n - 3)))
    for lead_k, k in (("결정 호출(1~10)", kd), ("그 전 호출(11~20)", kd - 1), ("20스텝 전(21~30)", kd - 2)):
        if k < 0: continue
        A = AS[k]                                                            # (10, 50, 7)
        x10, x50 = A[:, :10, :6].reshape(10, -1), A[:, :, :6].reshape(10, -1)
        d10 = np.linalg.norm(x10[:, None] - x10[None], axis=-1)[np.triu_indices(10, 1)]
        d50 = np.linalg.norm(x50[:, None] - x50[None], axis=-1)[np.triu_indices(10, 1)]
        mag10 = np.linalg.norm(x10, axis=1).mean()
        close_at = [(np.argmax(A[s, :, 6] > 0) if (A[s, :, 6] > 0).any() else 99) for s in range(10)]
        closes10 = [(A[s, :10, 6] > 0).any() for s in range(10)]
        pos = A[:, :10, :3].sum(1)                                           # 앞 10 스텝 위치 명령 합(이동 방향)
        rows.append(dict(task=f"{j['suite']}/t{j['task']}", init=j["init"], success=j["success"], grasp_ok=held, 시점=lead_k,
                         L2_앞10_중앙=np.median(d10), L2_앞10_최대=d10.max(), 명령크기_앞10=mag10, 상대퍼짐=np.median(d10) / mag10, L2_50_중앙=np.median(d50),
                         위치합_표준편차=pos.std(0).mean(), 위치합_크기=np.linalg.norm(pos, axis=1).mean(),
                         닫힘시점_범위=max(close_at) - min(close_at), 앞10닫힘_샘플수=int(sum(closes10)), 그리퍼_불일치=0 < sum(closes10) < 10))
D = pd.DataFrame(rows); D.to_csv(OUT / "diversity_stage2B.csv", index=False)
pd.set_option("display.width", 250)
print(f"첫 닫힘이 있는 에피소드 {D.drop_duplicates(['task','init']).shape[0]} / 360")
print(D.groupby("시점")[["L2_앞10_중앙", "L2_앞10_최대", "명령크기_앞10", "상대퍼짐", "L2_50_중앙", "위치합_표준편차", "위치합_크기", "닫힘시점_범위"]].median().round(3).to_string())
print("\n10 샘플 중 일부만 앞 10 스텝에 닫는 호출 비율 (그리퍼 결정이 샘플마다 갈림):"); print(D.groupby(["시점", "grasp_ok"]).그리퍼_불일치.agg(["mean", "size"]).round(3).to_string())
print("\n결정 호출, 파지 결과별 상대퍼짐 중앙:"); print(D[D.시점.str.startswith("결정")].groupby("grasp_ok").상대퍼짐.describe()[["count", "25%", "50%", "75%"]].round(3).to_string())
