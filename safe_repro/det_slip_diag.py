"""빠짐 사건 주변의 그리퍼 벌어짐 변화 진단 (감지 실패 원인). 출력 results_detect/slip_opening_change.csv"""
import pickle
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_detect"; pd.set_option("display.width", 250)
C = pickle.load(open(OUT / "episodes_cache.pkl", "rb")); R = pd.read_pickle(OUT / "slip_episode_results.pkl"); P = R[R.kind == "P"]
rows = []
for key, e in C.items():
    st, op, g = e["st"], e["op"], e["g"]; idx = {s: i for i, s in enumerate(st)}
    for x in e["ev"]:
        if x["type"] not in ("slip", "place_ok"): continue
        i = idx[x["r"]]; pre = op[max(i - 8, 0):max(i - 2, 1)].mean(); post = op[i:i + 15]
        rows.append(dict(task=key[0], init=key[1], type=x["type"], r=x["r"], 파지폭=pre, 이후최소=post.min(), 닫힘량=pre - post.min(), 열림량=post.max() - pre,
                         닫힘명령유지=(g[i:i + 15] > 0).mean(), 파지길이=x["r"] - x["hold_s"]))
D = pd.DataFrame(rows); D.to_csv(OUT / "slip_opening_change.csv", index=False)
s = D[D.type == "slip"]
print("빠짐 147: 놓친 뒤 15스텝 안 추가 닫힘량 분포(m)", s.닫힘량.quantile([.1, .25, .5, .75, .9]).round(4).to_dict())
print("  추가 닫힘 > 5mm:", int((s.닫힘량 > .005).sum()), " 1~5mm:", int(s.닫힘량.between(.001, .005).sum()), " <1mm:", int((s.닫힘량 < .001).sum()))
print("  파지 폭 <1cm (그릇 테두리 등 얇게 쥔 경우):", int((s.파지폭 < .01).sum()), " 그중 추가 닫힘 >5mm:", int(((s.파지폭 < .01) & (s.닫힘량 > .005)).sum()))
print("  놓친 직후 15스텝 중 닫힘 명령 비율 중앙:", s.닫힘명령유지.median())
print("\n과제별 (빠짐만): 개수, 파지폭 중앙, 추가닫힘 중앙, >5mm 비율")
print(s.groupby("task").agg(n=("r", "size"), 파지폭=("파지폭", "median"), 추가닫힘=("닫힘량", "median"), 큰닫힘=("닫힘량", lambda x: (x > .005).mean())).round(4).to_string())

# 추가 닫힘이 5mm 넘는데도 P 가 놓친 이유: 빠짐 시점에 '안정된 기준값'이 있었는가
rows = []
for key, e in C.items():
    st, op, g = e["st"], e["op"], e["g"]; idx = {s: i for i, s in enumerate(st)}
    for x in e["ev"]:
        if x["type"] != "slip": continue
        i = idx[x["r"]]; s = i
        while s > 0 and g[s - 1] > 0: s -= 1
        ts = next((t for t in range(s + 5, len(st)) if t >= 3 and abs(op[t] - op[t - 3]) < 5e-4), None)
        pre = op[max(i - 8, 0):max(i - 2, 1)].mean(); drop = pre - op[i:i + 15].min()
        cat = ("닫힘 명령 아님" if g[i] <= 0 else "기준값 없음(안정 전)" if ts is None or ts >= i + 15 else
               "안정 시점이 놓친 뒤" if ts >= i - 5 else "닫힘 명령 시작~놓침 <15스텝" if i - s < 15 else "정상 조건")
        rows.append(dict(task=key[0], init=key[1], r=x["r"], 추가닫힘=drop, 범주=cat, 닫힘후경과=i - s, 기준대비_닫힘=(op[ts] - op[i:i + 15].min()) if ts is not None and ts < i else np.nan))
Q = pd.DataFrame(rows); Q.to_csv(OUT / "slip_reference_check.csv", index=False)
print("\n빠짐 147: P 감지 조건 충족 여부"); print(pd.crosstab(Q.범주, Q.추가닫힘 > .005).to_string())
q = Q[(Q.범주 == "정상 조건") & (Q.추가닫힘 > .005)]; print("정상 조건 & 추가닫힘>5mm:", len(q), " 기준값 대비 닫힘 중앙", round(q.기준대비_닫힘.median(), 4), " 닫힘 시작 후 경과 중앙", q.닫힘후경과.median())
