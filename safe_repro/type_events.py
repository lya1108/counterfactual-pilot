"""유형별 실패 사건과 비교 기준점(anchor) 추출. 기존 데이터만. 출력 results_types/anchors.csv, samples.csv
세 유형 모두 '같은 행동 단계의 정상 사례' 와 비교하도록 anchor 를 둔다 (진행 단계 차이로 갈리는 것을 막기 위함).
  헛파지   anchor = 그리퍼 '닫힘' 명령 시작 t_c (이미 쥐고 있지 않을 때, 닫힘 5 스텝 이상)
           결과: 정상 파지 = 40 스텝 안에 물체가 들림(접촉 & 받침 없음 3 스텝) 후 15 스텝 이상 유지
                 빈손 = 닫힘 5 스텝 이후 접촉 비율 <20%      닫는 중 이탈 = 들렸다가 15 스텝 안에 접촉이 끊김
                 접촉만 = 접촉했으나 40 스텝 안에 들지 못함 (해석이 모호해 주 분석에서는 제외, 민감도로 포함)
  파지 후 이탈 anchor = 들린 뒤 15 스텝 이상 유지된 파지 구간 시작 s
           양성: 닫힘 명령 상태에서 손가락 접촉이 끊긴 놓음 (받쳐진 채 쥔 경우 제외)   음성: 정상 내려놓기(목표 충족) 또는 쥔 채 성공 종료
  잘못 놓음 anchor = 그리퍼 '열림' 명령 시작 t_open (쥐고 있을 때)
           양성: 열어 놓았고 그 물체의 목표 술어 미충족, 손가락 접촉이 끊김   음성: 목표 충족(2목표 과제의 중간 내려놓기 포함)
표본 = anchor 이전(또는 파지 구간 안)의 정책 호출. 접촉·물체 위치는 정답 라벨과 진단 기준선에만 쓴다.
"""
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_types"
C = pickle.load(open(HERE / "results_detect/episodes_cache.pkl", "rb"))
def qang(q, q0): return 2 * np.arccos(np.abs((q * q0).sum(-1)).clip(0, 1))
anchors, samples = [], []
for src in ("stage2_A", "stage3_A"):
    for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
        if not l.strip(): continue
        j = json.loads(l); key = (f"{j['suite']}/t{j['task']}", j["init"]); e = C[key]; z = np.load(HERE / "data" / src / j["npz"])
        st, g, op, cs = e["st"], e["g"], e["op"], e["cs"]; n = len(st)
        T, Sp = z["obj_touch"], z["obj_support"]; H = T & ~Sp; eef, P = z["eef"], z["obj_pos"]; tilt = qang(z["obj_quat"], z["obj_quat0"][None])
        names = [str(x) for x in z["object_names"]]; aid = 0
        def phys(c, o):
            i = max(min(c - 1, n - 1), 0); ip = max(i - 5, 0); rel = P[i, o] - eef[i]
            return dict(f_dx=rel[0], f_dy=rel[1], f_dz=rel[2], f_dist=float(np.linalg.norm(rel)), f_tilt=tilt[i, o], f_lift=P[i, o, 2] - P[0, o, 2],
                        p_open=op[i], p_z=eef[i, 2], p_vx=eef[i, 0] - eef[ip, 0], p_vy=eef[i, 1] - eef[ip, 1], p_vz=eef[i, 2] - eef[ip, 2])
        def add_samples(a, lo, hi, ref, kind):
            for k, c in enumerate(cs):
                if lo <= c < hi: samples.append(dict(a, k=k, c=int(c), lead=int(ref - c) if kind != "drop" else None, since=int(c - lo) if kind == "drop" else None, **phys(int(c), a["obj_i"])))
        # ---- 헛파지
        on = [i for i in range(1, n) if g[i] > 0 and g[i - 1] <= 0]; prev_end = 0
        for t in on:
            en = next((u for u in range(t, n) if g[u] <= 0), n)
            if en - t < 5 or H[max(t - 1, 0)].any(): prev_end = en; continue
            w = range(t, min(en, t + 40)); est = None
            for u in w:
                hh = np.where(H[u:u + 3].all(0))[0] if u + 3 <= n else []
                if len(hh): est = (u, int(hh[0])); break
            if est:
                u, o = est; lost = next((v for v in range(u, min(u + 15, n - 10)) if not T[v:v + 10, o].any()), None)
                res = "닫는중이탈" if lost is not None else "정상파지"
            else:
                o = int(np.argmin(np.linalg.norm(P[t] - eef[t], axis=1))); tw = T[t + 5:min(en, t + 40)].any(1)
                res = "빈손" if len(tw) == 0 or tw.mean() < 0.2 else "접촉만"
            a = dict(task=key[0], init=key[1], success=int(j["success"]), type="grasp", aid=aid, t=int(st[t]), result=res, obj=names[o], obj_i=o); anchors.append(a); aid += 1
            add_samples(a, max(prev_end, 0), int(st[t]), int(st[t]), "grasp"); prev_end = en
        # ---- 파지 후 이탈 / 잘못 놓음 (det_events 의 파지 구간·놓음 사건 재사용)
        for b in e["bouts"]:
            o = names.index(b["obj"]); s, r = b["s"], b["r"]
            if b["end"] == "end_holding": res = "정상" if j["success"] else None; r_ = int(st[-1])
            else:
                r_ = r; i = list(st).index(r); touch_kept = T[i:i + 10, o].mean() >= 0.5
                res = {"place_ok": "정상", "slip": None if touch_kept else "이탈"}.get(b["end"])
            if res is not None and r_ - s >= 15:
                a = dict(task=key[0], init=key[1], success=int(j["success"]), type="drop", aid=aid, t=s, r=r_, result=res, obj=b["obj"], obj_i=o); anchors.append(a); aid += 1
                add_samples(a, s, r_, r_, "drop")
        for x in e["ev"]:
            if x["type"] not in ("place_ok", "wrong") or x["t_open"] is None or pd.isna(x["t_open"]): continue
            o = names.index(x["obj"]); i = list(st).index(x["r"])
            if x["type"] == "wrong" and T[i:i + 10, o].mean() >= 0.5: continue
            a = dict(task=key[0], init=key[1], success=int(j["success"]), type="place", aid=aid, t=int(x["t_open"]), r=x["r"], result="정상" if x["type"] == "place_ok" else "잘못놓음", obj=x["obj"], obj_i=o)
            anchors.append(a); aid += 1; add_samples(a, int(x["hold_s"]), int(x["t_open"]), int(x["t_open"]), "place")
A = pd.DataFrame(anchors); S = pd.DataFrame(samples); A.to_csv(OUT / "anchors.csv", index=False); S.to_csv(OUT / "samples.csv", index=False)
print(pd.crosstab([A.type, A.result], A.success, margins=True).to_string())
print("\n표본(호출) 수:", S.groupby(["type", "result"]).size().to_dict())
