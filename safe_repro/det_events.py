"""Detection 오프라인 평가용 사건 목록과 호출별 시계열 캐시. 기존 데이터만 읽는다. 출력: results_detect/.
사건 정의 (시뮬레이터 접촉·목표 술어 = 정답 라벨 전용):
  잡음   held_j = obj_touch & ~obj_support. 3 스텝 연속이면 파지 시작, 10 스텝 연속 안 잡히면 그 첫 스텝 r 이 놓음.
  놓음 종류   place_ok : 놓은 물체 자신의 목표 술어가 r ~ (같은 물체 재파지 전 / 종료) 사이 한 번이라도 참   (2목표 과제의 중간 내려놓기 포함)
             wrong    : 목표 미충족 + 그리퍼 '열림' 명령이 r-8 ~ r+2 에 있음
             slip     : 목표 미충족 + 그 구간 내내 '닫힘' 명령
             nongoal  : 목표가 없는 물체를 놓음
  terminal   성공 에피소드가 놓음 기록 없이(쥔 채, 또는 놓은 지 10 스텝 안에) 끝남 = 마지막 정상 내려놓기.
그리퍼 명령 = 실행된 행동(호출당 앞 10개)의 7번째 값 (>0 닫힘).
"""
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_detect"

def runs(m):
    """bool 배열의 True 구간 [(s, e)) 목록"""
    d = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))

def episode(z, j):
    st = z["step"].astype(int); n = len(st); a = z["actions"]; cs = z["call_step"].astype(int)
    g = np.concatenate([a[k, :10, 6] for k in range(len(a))])[:n]
    op = z["opening"].astype(float); H = z["obj_touch"] & ~z["obj_support"]; G = z["goal"]
    names = [str(x) for x in z["object_names"]]; gn = j["goal_names"]
    ev, bouts = [], []
    for o in range(len(names)):
        h = H[:, o]; t = 0; own = [i for i, s in enumerate(gn) if names[o] in s.split()]
        while t < n:
            if t + 3 <= n and h[t:t + 3].all():
                s0 = t; u = t
                while u < n:
                    if not h[u]:
                        gap = h[u:u + 10]
                        if len(gap) == 10 and not gap.any(): break
                        if len(gap) < 10 and not gap.any(): break
                    u += 1
                if u >= n: bouts.append(dict(obj=names[o], s=s0, r=None, end="end_holding")); break
                r = u; nxt = next((v for v in range(r + 10, n - 2) if h[v:v + 3].all()), n)
                ok = bool(own) and bool(G[r:nxt][:, own].all(1).any())
                cmd_open = bool((g[max(r - 8, 0):r + 3] < 0).any())
                if cmd_open:
                    idx = [v for v in range(max(r - 8, 1), min(r + 3, n)) if g[v] < 0 and g[v - 1] > 0]
                    t_open = idx[0] if idx else max(r - 8, 0)
                else: t_open = None
                typ = "place_ok" if ok else ("nongoal" if not own else ("wrong" if cmd_open else "slip"))
                ev.append(dict(obj=names[o], hold_s=int(st[s0]), r=int(st[r]), t_open=int(st[t_open]) if t_open is not None else None, type=typ, truncated=n - r < 10, next_hold=int(st[nxt]) if nxt < n else None))
                bouts.append(dict(obj=names[o], s=s0, r=r, end=typ)); t = nxt
            else: t += 1
    if j["success"] and not any(e["type"] == "place_ok" and e["r"] >= st[-1] - 15 for e in ev):
        last_open = [v for v in range(1, n) if g[v] < 0 and g[v - 1] > 0]
        t_open = last_open[-1] if last_open and g[-1] < 0 else n - 1
        ev.append(dict(obj=None, hold_s=None, r=None, t_open=int(st[t_open]), type="terminal", truncated=True, next_hold=None))
    return dict(g=g, op=op, cs=cs, st=st, ev=ev, bouts=[dict(b, s=int(st[b["s"]]), r=int(st[b["r"]]) if b["r"] is not None else None) for b in bouts])

if __name__ == "__main__":
    cache, rows = {}, []
    for src in ("stage2_A", "stage3_A"):
        for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
            if not l.strip(): continue
            j = json.loads(l); key = (f"{j['suite']}/t{j['task']}", j["init"]); z = np.load(HERE / "data" / src / j["npz"])
            e = episode(z, j); e["success"] = bool(j["success"]); e["n_steps"] = j["n_steps"]; e["suf"] = z["suf_mean"].astype(np.float32); cache[key] = e
            for x in e["ev"]: rows.append(dict(task=key[0], init=key[1], success=int(j["success"]), **x))
    pickle.dump(cache, open(OUT / "episodes_cache.pkl", "wb"))
    E = pd.DataFrame(rows); E.to_csv(OUT / "events.csv", index=False)
    print(pd.crosstab(E.type, E.success, margins=True).to_string())
    # 정정 기준(놓침 176 = 빠짐 111 + 잘못 놓음 65)과 대조: 실패 에피소드의 첫 놓음
    RL = pd.read_csv(HERE / "results_regrasp/release_labels.csv"); GE = pd.read_csv(HERE / "results_diag/grasp_episodes.csv"); K = pd.read_csv(HERE / "results_diag/grasp_release_kind.csv")[["task", "init", "kind"]]
    ref = GE[(GE.fail == 1) & (GE.stage == "잡았다놓침")].merge(RL, on=["task", "init"]).merge(K, on=["task", "init"]); ref = ref[~ref.placed_ok]
    m = ref.merge(E, left_on=["task", "init", "obj", "t_rel"], right_on=["task", "init", "obj", "r"], how="left")
    print("\n정정 기준 놓침", len(ref), ref.kind.value_counts().to_dict(), "| 이번 사건 목록과 일치:", int(m.type.notna().sum()))
    print(pd.crosstab(m.kind, m.type.fillna("불일치")).to_string())
