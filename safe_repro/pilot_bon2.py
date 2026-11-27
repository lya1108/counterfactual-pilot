"""헛파지 위험 상태 Best-of-4 파일럿 재개판. pilot_bon.py·libero_env.py 는 수정하지 않는다.
바뀐 점: (1) 판정을 type_events.py 와 똑같이(5스텝 미만 닫힘·이미 쥔 경우 제외) judge2 로. (2) 분기에 restore_fix.snapshot2/restore2 사용(관측기 내부 상태까지 복원). 출력 results_pilot2/.
정책·샘플링(노이즈 스케일 1, Euler 10, batch=1, TokenTap)·시드 규칙·후보 시드·판정 규칙·위험 상태 20개(results_pilot/selected_states.csv)·
Random-of-4 선택(default_rng(7))은 pilot_bon.py 와 같다.
재현성 점검(상태마다):
  a 재생: 저장 eef <=1mm, 매 호출 행동 = 저장 행동, 후보 0 = 저장 행동
  b 복원 없이 이어서 돈 닫힌 루프(연속 경로)와 복원 후 후보 0 분기를 비교: 매 호출 행동, 매 스텝 관측(영상 포함) 해시, eef
  c 후보 0 분기 eef 와 저장 eef 차 <=1mm, 첫 파지 판정 = 저장 판정
  d (검증 단계) 후보 0 분기를 한 번 더 돌려 두 분기가 같은지
하나라도 실패하면 즉시 중단.
"""
from __future__ import annotations
import argparse, json, os, sys, time, hashlib
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import pilot_bon as PB                     # judge, policy, 상수 (main 은 실행 안 됨)
from restore_fix import snapshot2, restore2
from fasi.envs.libero_env import LiberoTask
from conditions import StateLogger
from token_tap import TokenTap
from vla_setup import make_vla
OUT = HERE / "results_pilot2"; OFF, TOL, W_CLOSE = PB.OFF, PB.TOL, PB.W_CLOSE

def judge2(g, T, H):
    """type_events.py 헛파지 규칙과 동일: 닫힘 명령 구간이 5스텝 이상이고 시작 직전에 쥐고 있지 않은 첫 닫힘을 anchor 로 삼는다."""
    n = len(g)
    for t in range(n):
        if not (g[t] > 0 and (g[t - 1] if t > 0 else -1.0) <= 0): continue
        en = next((u for u in range(t, n) if g[u] <= 0), n)
        if en - t < 5 or (t > 0 and H[t - 1].any()): continue
        est = None
        for u in range(t, min(en, t + 40)):
            if u + 3 <= n:
                hh = np.where(H[u:u + 3].all(0))[0]
                if len(hh): est = (u, int(hh[0])); break
        if est:
            u, o = est; lost = next((v for v in range(u, min(u + 15, n - 10)) if not T[v:v + 10, o].any()), None)
            return ("닫는중이탈" if lost is not None else "정상파지"), t
        tw = T[t + 5:min(en, t + 40)].any(1)
        return ("빈손" if len(tw) == 0 or tw.mean() < 0.2 else "접촉만"), t
    return "닫힘없음", None

def first_anchor(g):
    """5스텝 이상 이어진 첫 닫힘 시작 인덱스 (진행 중 종료 판정용)"""
    for t in range(len(g)):
        if g[t] > 0 and (g[t - 1] if t > 0 else -1.0) <= 0 and len(g) - t >= 5 and all(x > 0 for x in g[t:t + 5]): return t
    return None

def ohash(obs): return hashlib.md5(b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs))).hexdigest()

def rollout(vla, tap, task, first_chunk, tid, init, t_start, off):
    """현재 환경 상태에서 first_chunk 의 앞 10스텝 실행 후 정책으로 계속. pilot_bon.branch 와 같은 종료 규칙."""
    log = StateLogger(task); g, t, a = [], t_start, first_chunk; done = False; acts, hashes = [first_chunk], []
    while t < task.max_steps:
        for j in range(10):
            task.step(a[j]); g.append(float(a[j][6])); t += 1; log.record(t); hashes.append(ohash(task.obs))
            if task.success(): done = True; break
        if done: break
        fa = first_anchor(g)
        if fa is not None and t - (t_start + fa) >= 66: break
        if fa is None and t - t_start >= W_CLOSE: break
        a = PB.policy(vla, tap, task, 1000 * tid + 17 * init + t + off); acts.append(a)
    p = log.pack(); T = p["obj_touch"]; H = T & ~p["obj_support"]
    res, tc = judge2(np.array(g), T, H)
    if done and res != "정상파지" and H.any(): res = "정상파지(성공종료)"
    return dict(result=res, t_close=None if tc is None else t_start + tc, eef=p["eef"], acts=acts, hashes=hashes, success_end=done)

def same(x, y):
    n = min(len(x["acts"]), len(y["acts"])); m = min(len(x["hashes"]), len(y["hashes"]))
    da = max(float(np.abs(x["acts"][i] - y["acts"][i]).max()) for i in range(n)); ne = min(len(x["eef"]), len(y["eef"]))
    return dict(act_max=da, obs_same=x["hashes"][:m] == y["hashes"][:m] and len(x["hashes"]) == len(y["hashes"]),
                eef_max=float(np.abs(x["eef"][:ne] - y["eef"][:ne]).max()), result_same=x["result"] == y["result"])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["validate", "full"], required=True); args = ap.parse_args()
    S = pd.read_csv(HERE / "results_pilot/selected_states.csv"); idx = range(0, 3) if args.phase == "validate" else range(3, len(S))
    rnd = np.random.default_rng(7).integers(0, 4, len(S))
    fout = OUT / "pilot_results.jsonl"; done = {json.loads(l)["i"] for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None
    for i in idx:
        if i in done: continue
        r = S.iloc[i]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init = int(r.init); kt = int(r.k_trig); t0 = time.time()
        z = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); st_eef, st_act = z["eef"], z["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        task.reset(init); t = 0; eef = []; act_dev = 0.0
        for k in range(kt):
            a = PB.policy(vla, tap, task, 1000 * tid + 17 * init + t); act_dev = max(act_dev, float(np.abs(a - st_act[k]).max()))
            for j in range(10): task.step(a[j]); t += 1; eef.append(task.eef().copy())
        rep_dev = float(np.abs(np.array(eef) - st_eef[:len(eef)]).max()) if eef else 0.0
        cands = [PB.policy(vla, tap, task, 1000 * tid + 17 * init + t + OFF * s) for s in range(4)]
        c0_dev = float(np.abs(cands[0] - st_act[kt]).max()); snap = snapshot2(task)
        cont = rollout(vla, tap, task, cands[0], tid, init, t, 0)                     # 복원 없는 연속 경로
        res = {}
        for s in range(4):
            for cond, off in (("i", 0), ("ii", OFF * s)):
                if s == 0 and cond == "ii": res[(s, cond)] = res[(0, "i")]; continue
                restore2(task, snap); res[(s, cond)] = rollout(vla, tap, task, cands[s], tid, init, t, off)
        b0 = res[(0, "i")]; ne = min(len(b0["eef"]), len(st_eef) - t)
        base_dev = float(np.abs(b0["eef"][:ne] - st_eef[t:t + ne]).max()) if ne > 0 else 0.0
        vs_cont = same(cont, b0); rep2 = None
        if args.phase == "validate": restore2(task, snap); rep2 = same(b0, rollout(vla, tap, task, cands[0], tid, init, t, 0))
        # 저장 에피소드를 같은 구간(발동 ~ 분기 종료 스텝)·같은 규칙(judge2)으로 판정한 값과 비교한다
        n_b = len(b0["eef"]); gs = np.concatenate([st_act[k, :10, 6] for k in range(len(st_act))])[t:t + n_b]
        Ts = z["obj_touch"][t:t + n_b]; stored, _ = judge2(gs, Ts, Ts & ~z["obj_support"][t:t + n_b])
        if z["obj_touch"].shape[0] <= t + n_b - 1 and stored != "정상파지" and bool(np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz")["goal"][-1].all()): stored += "(성공종료)"
        checks = dict(replay=rep_dev <= TOL and act_dev == 0.0 and c0_dev == 0.0,
                      vs_continuous=vs_cont["act_max"] == 0.0 and vs_cont["obs_same"] and vs_cont["eef_max"] == 0.0,
                      vs_stored=base_dev <= TOL and (b0["result"] == stored or b0["result"].startswith("정상파지") and stored.startswith("정상파지")),
                      repeat=True if rep2 is None else (rep2["act_max"] == 0.0 and rep2["obs_same"] and rep2["eef_max"] == 0.0))
        X10 = np.stack([c[:10, :6].ravel() for c in cands]); X50 = np.stack([c[:, :6].ravel() for c in cands])
        rec = dict(i=i, task=r.task, init=init, k_trig=kt, t_trig=t, score=float(r.score), th=float(r.th), stored_first_grasp_same_window=stored, stored_first_grasp_fullep=r.first_grasp_result,
                   replay_eef_dev=rep_dev, replay_act_dev=act_dev, cand0_act_dev=c0_dev, base_vs_stored_eef=base_dev, base_vs_continuous=vs_cont, repeat=rep2, checks=checks,
                   pair_L2_first10=[float(np.linalg.norm(X10[a_] - X10[b_])) for a_ in range(4) for b_ in range(a_ + 1, 4)],
                   pair_L2_chunk50=[float(np.linalg.norm(X50[a_] - X50[b_])) for a_ in range(4) for b_ in range(a_ + 1, 4)],
                   cand_grip_first10_closes=[bool((c[:10, 6] > 0).any()) for c in cands],
                   plan_close_idx=[int(np.argmax(c[:, 6] > 0)) if (c[:, 6] > 0).any() else -1 for c in cands],
                   results={f"{s}{c}": res[(s, c)]["result"] for s in range(4) for c in ("i", "ii")},
                   t_close={f"{s}{c}": res[(s, c)]["t_close"] for s in range(4) for c in ("i", "ii")},
                   branch_eef_max_dev_from_base={f"{s}{c}": float(np.abs(res[(s, c)]["eef"][:min(len(res[(s, c)]["eef"]), len(b0["eef"]))] - b0["eef"][:min(len(res[(s, c)]["eef"]), len(b0["eef"]))]).max()) for s in range(4) for c in ("i", "ii")},
                   random_pick=int(rnd[i]), sec=round(time.time() - t0, 1))
        with open(fout, "a") as fh: fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}] {r.task} i{init} k{kt}: 점검 {checks} | 저장 대비 eef {base_dev:.1e} m | 연속 경로 대비 {vs_cont} | 반복 {rep2} | 결과 {rec['results']} | {rec['sec']}s", flush=True)
        if not all(checks.values()): print(f"STOP: 상태 {i} 재현성 점검 실패 -> 즉시 중단", flush=True); break
    if task is not None: task.close()
    tap.close()

if __name__ == "__main__":
    main()
