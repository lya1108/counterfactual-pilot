"""restore 수정안 검증 (libero_env.py 는 수정하지 않고 바깥에서 감싼다). 정책 추론 없음, 저장 행동만.
원인: robosuite Observable 의 내부 샘플링 상태(_time_since_last_sample, _current_delay, _current_observed_value, _sampled)가
     snapshot 에 없다. restore 의 regenerate_obs_from_state 가 관측기를 강제 갱신하면서 이 상태를 바꾸고, 이후 관측이
     한 물리 하위스텝(0.002 s) 어긋난 시점에서 샘플된다. 물리 상태(qpos/qvel)는 그대로 같다.
수정: snapshot2 = 기존 snapshot + 모든 관측기의 내부 상태 + data.ctrl.  restore2 = 기존 restore 뒤 그것들을 되돌리고 task.obs 를 snapshot 시점 관측으로.
검증: 상태 2개(파일럿 검증 상태 0·1), 상태마다 복원 없는 경로 A 와 복원 경로 3회(B,C,D)를 비교. 관측 전체(영상 포함)·물리·저장 eef.
"""
import os, sys, copy, json
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
for p in (ROOT / "xattn_detector", ROOT / "safe_detector", ROOT / "reward_guidance"): sys.path.insert(0, str(p))
import jb; jb.enter()
from fasi.envs.libero_env import LiberoTask
OBS_KEYS = ("_time_since_last_sample", "_current_delay", "_current_observed_value", "_sampled")

def snapshot2(task):
    s = task.snapshot(); e = task.e
    s["observables"] = {n: {k: copy.deepcopy(getattr(o, k)) for k in OBS_KEYS} for n, o in e._observables.items()}
    s["ctrl_arr"] = np.array(e.sim.data.ctrl, copy=True); return s

def restore2(task, s):
    task.restore(s); e = task.e
    for n, o in e._observables.items():
        for k, v in s["observables"][n].items(): setattr(o, k, copy.deepcopy(v))
    e.sim.data.ctrl[:] = s["ctrl_arr"]; task.obs = {k: np.array(v, copy=True) for k, v in s["obs"].items()}; return task.obs

def run_case(suite, tid, init, src, t_br, n_after=60):
    z = np.load(HERE / "data" / src / f"{suite}_t{tid}_i{init}.npz"); acts = np.concatenate([z["actions"][k, :10] for k in range(len(z["actions"]))]); st_eef = z["eef"]
    t_end = min(t_br + n_after, len(acts)); task = LiberoTask(suite, tid)
    def step_rec(t):
        recs = []
        while t < t_end:
            task.step(acts[t]); t += 1
            recs.append(dict(obs={k: np.array(v, copy=True) for k, v in task.obs.items()}, qpos=task.e.sim.data.qpos.copy(), qvel=task.e.sim.data.qvel.copy()))
        return recs
    task.reset(init); t = 0
    while t < t_br: task.step(acts[t]); t += 1
    obs0 = {k: np.array(v, copy=True) for k, v in task.obs.items()}; s_old = task.snapshot(); s_new = snapshot2(task)
    A = step_rec(t_br)
    paths = {}
    for nm, (fn, s) in {"기존restore_1": (task.restore, s_old), "기존restore_2": (task.restore, s_old), "수정restore_1": (lambda x: restore2(task, x), s_new),
                         "수정restore_2": (lambda x: restore2(task, x), s_new), "수정restore_3": (lambda x: restore2(task, x), s_new)}.items():
        fn(s); o_r = {k: np.array(v, copy=True) for k, v in task.obs.items()}
        paths[nm] = (max(float(np.abs(o_r[k].astype(float) - obs0[k].astype(float)).max()) for k in obs0), step_rec(t_br))
    out = {}
    def cmp(X, Y):
        first = None; mo = mp = me = 0.0
        for i, (x, y) in enumerate(zip(X, Y)):
            do = max(float(np.abs(x["obs"][k].astype(float) - y["obs"][k].astype(float)).max()) for k in x["obs"])
            dp = max(float(np.abs(x["qpos"] - y["qpos"]).max()), float(np.abs(x["qvel"] - y["qvel"]).max()))
            de = float(np.abs(x["obs"]["robot0_eef_pos"] - y["obs"]["robot0_eef_pos"]).max())
            if (do > 0 or dp > 0) and first is None: first = t_br + i + 1
            mo, mp, me = max(mo, do), max(mp, dp), max(me, de)
        return dict(첫불일치=first, 관측최대차=mo, 물리최대차=mp, eef최대차_m=me)
    eA = np.array([r["obs"]["robot0_eef_pos"] for r in A])
    out["A(복원없음) vs 저장eef"] = dict(eef최대차_m=float(np.abs(eA - st_eef[t_br:t_end]).max()))
    for nm, (d0, P) in paths.items():
        r = cmp(A, P); r["복원직후_관측차"] = d0; r["vs 저장eef_m"] = float(np.abs(np.array([x["obs"]["robot0_eef_pos"] for x in P]) - st_eef[t_br:t_end]).max()); out[f"A vs {nm}"] = r
    for a_, b_ in (("기존restore_1", "기존restore_2"), ("수정restore_1", "수정restore_2"), ("수정restore_2", "수정restore_3")):
        out[f"{a_} vs {b_}"] = cmp(paths[a_][1], paths[b_][1])
    task.close(); return out

if __name__ == "__main__":
    res = {}
    for case in (("libero_goal", 0, 21, "stage3_A", 240), ("libero_10", 0, 29, "stage3_A", 50)):
        k = f"{case[0]}/t{case[1]} i{case[2]} t={case[4]}"; res[k] = run_case(*case)
        print(f"\n### {k}")
        for nm, r in res[k].items(): print(f"  {nm:30s} " + ", ".join(f"{a}={(f'{b:.2e}' if isinstance(b, float) else b)}" for a, b in r.items()))
    json.dump(res, open(HERE / "results_restore/fix_check.json", "w"), ensure_ascii=False, indent=1)
