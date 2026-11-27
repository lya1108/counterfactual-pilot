"""Best-of-4 파일럿 완료판. 고정 순서(results_pilot3/candidate_order.csv)로 최대 30개 상태를 재생 검증하고, 재생이 저장 기록과 맞는 상태만
평가해 유효 20개가 모이면 멈춘다. 정책·샘플링·후보 시드·분기(snapshot2/restore2)·판정(judge2 = type_events 규칙)·평가 창은 pilot_bon2.py 와 같다.
제외: 재생(발동 전) 불일치 또는 발동 뒤 기본 후보 분기가 저장 기록과 불일치(1mm 초과 또는 같은 창 판정 불일치).
즉시 중단: 복원 경로가 복원 없는 연속 경로와 다를 때(복원 재현성 문제). 출력 results_pilot3/."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import pilot_bon as PB, pilot_bon2 as P2
from restore_fix import snapshot2, restore2
from fasi.envs.libero_env import LiberoTask
from token_tap import TokenTap
from vla_setup import make_vla
OUT = HERE / "results_pilot3"; OFF, TOL = PB.OFF, PB.TOL; MAX_CHECK, N_VALID = 30, 20

def main():
    O = pd.read_csv(OUT / "candidate_order.csv"); fout = OUT / "pilot_results.jsonl"
    prev = [json.loads(l) for l in fout.read_text().splitlines()] if fout.exists() else []
    done = {r["i"] for r in prev}; n_valid = sum(r["status"] == "평가" for r in prev)
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None
    for i in range(min(MAX_CHECK, len(O))):
        if n_valid >= N_VALID: break
        if i in done: continue
        r = O.iloc[i]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init = int(r.init); kt = int(r.k_trig); t0 = time.time()
        z = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); st_eef, st_act = z["eef"], z["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        task.reset(init); t = 0; eef = []; act_dev = 0.0; first_bad = None
        for k in range(kt):
            a = PB.policy(vla, tap, task, 1000 * tid + 17 * init + t); d = float(np.abs(a - st_act[k]).max()); act_dev = max(act_dev, d)
            if d > 0 and first_bad is None: first_bad = t
            for j in range(10): task.step(a[j]); t += 1; eef.append(task.eef().copy())
        rep_dev = float(np.abs(np.array(eef) - st_eef[:len(eef)]).max()) if eef else 0.0
        base = dict(i=i, task=r.task, init=init, k_trig=kt, t_trig=t, score=float(r.score), th=float(r.th), stored_first_grasp_fullep=r.first_grasp_result,
                    replay_eef_dev=rep_dev, replay_act_dev=act_dev, replay_first_mismatch_step=first_bad)
        cands = [PB.policy(vla, tap, task, 1000 * tid + 17 * init + t + OFF * s) for s in range(4)]; c0_dev = float(np.abs(cands[0] - st_act[kt]).max())
        if not (rep_dev <= TOL and act_dev == 0.0 and c0_dev == 0.0):
            rec = dict(base, cand0_act_dev=c0_dev, status="제외", reason="재생 불일치(발동 전)" if (rep_dev > TOL or act_dev > 0) else "후보0 행동 불일치", sec=round(time.time() - t0, 1))
            open(fout, "a").write(json.dumps(rec, ensure_ascii=False) + "\n"); print(f"[{i}] {r.task} i{init}: 제외 - {rec['reason']} (eef {rep_dev:.1e} m, 행동 {act_dev:.2f})", flush=True); continue
        snap = snapshot2(task); cont = P2.rollout(vla, tap, task, cands[0], tid, init, t, 0); res = {}
        for s in range(4):
            for cond, off in (("i", 0), ("ii", OFF * s)):
                if s == 0 and cond == "ii": res[(s, cond)] = res[(0, "i")]; continue
                restore2(task, snap); res[(s, cond)] = P2.rollout(vla, tap, task, cands[s], tid, init, t, off)
        b0 = res[(0, "i")]; vs_cont = P2.same(cont, b0)
        if not (vs_cont["act_max"] == 0.0 and vs_cont["obs_same"] and vs_cont["eef_max"] == 0.0):
            print(f"STOP: 상태 {i} 복원 경로가 연속 경로와 다름 {vs_cont} -> 즉시 중단", flush=True)
            open(fout, "a").write(json.dumps(dict(base, status="중단", reason="복원 재현성", vs_continuous=vs_cont), ensure_ascii=False) + "\n"); break
        n_b = len(b0["eef"]); ne = min(n_b, len(st_eef) - t); base_dev = float(np.abs(b0["eef"][:ne] - st_eef[t:t + ne]).max()) if ne > 0 else 0.0
        gs = np.concatenate([st_act[k, :10, 6] for k in range(len(st_act))])[t:t + n_b]; Ts = z["obj_touch"][t:t + n_b]
        stored, _ = P2.judge2(gs, Ts, Ts & ~z["obj_support"][t:t + n_b])
        ok = base_dev <= TOL and (b0["result"] == stored or (b0["result"].startswith("정상파지") and stored.startswith("정상파지")))
        X10 = np.stack([c[:10, :6].ravel() for c in cands]); X50 = np.stack([c[:, :6].ravel() for c in cands])
        rec = dict(base, cand0_act_dev=c0_dev, base_vs_stored_eef=base_dev, stored_first_grasp_same_window=stored, base_vs_continuous=vs_cont,
                   status="평가" if ok else "제외", reason=None if ok else "발동 뒤 기본 후보가 저장 기록과 불일치",
                   pair_L2_first10=[float(np.linalg.norm(X10[a_] - X10[b_])) for a_ in range(4) for b_ in range(a_ + 1, 4)],
                   pair_L2_chunk50=[float(np.linalg.norm(X50[a_] - X50[b_])) for a_ in range(4) for b_ in range(a_ + 1, 4)],
                   cand_grip_first10_closes=[bool((c[:10, 6] > 0).any()) for c in cands], plan_close_idx=[int(np.argmax(c[:, 6] > 0)) if (c[:, 6] > 0).any() else -1 for c in cands],
                   results={f"{s}{c}": res[(s, c)]["result"] for s in range(4) for c in ("i", "ii")}, t_close={f"{s}{c}": res[(s, c)]["t_close"] for s in range(4) for c in ("i", "ii")},
                   random_pick=int(r.rand_pick), sec=round(time.time() - t0, 1))
        open(fout, "a").write(json.dumps(rec, ensure_ascii=False) + "\n"); n_valid += ok
        print(f"[{i}] {r.task} i{init}: {rec['status']} (유효 {n_valid}) 저장 대비 {base_dev:.1e} m, 같은 창 저장 {stored} | {rec['results']} | {rec['sec']}s", flush=True)
    if task is not None: task.close()
    tap.close(); print(f"끝: 유효 {n_valid}개", flush=True)

if __name__ == "__main__":
    main()
