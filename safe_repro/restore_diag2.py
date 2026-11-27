"""restore 진단 2: 스텝별로 물리 상태(qpos,qvel,act,ctrl,qacc_warmstart,time)와 관측 eef, 그리고 깊은 객체 상태
(컨트롤러·로봇 버퍼·그리퍼·관측기(observable) 내부 타이머·환경 카운터)를 기록해 A(복원 없음)와 B·C(복원) 의 첫 차이를 찾는다.
희소 행렬 구조 필드(efc_J_colind 등)는 초기화되지 않은 메모리라 제외한다."""
import os, sys
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
for p in (ROOT / "xattn_detector", ROOT / "safe_detector", ROOT / "reward_guidance"): sys.path.insert(0, str(p))
import jb; jb.enter()
from fasi.envs.libero_env import LiberoTask
T_BR, T_END = 240, 300
z = np.load(HERE / "data/stage3_A/libero_goal_t0_i21.npz"); acts = np.concatenate([z["actions"][k, :10] for k in range(len(z["actions"]))])
task = LiberoTask("libero_goal", 0); e = task.e; rob = e.robots[0]

def walk(obj, prefix, out, depth, seen):
    if id(obj) in seen or depth > 3: return
    seen.add(id(obj))
    items = obj.items() if isinstance(obj, dict) else (vars(obj).items() if hasattr(obj, "__dict__") else [])
    for k, v in list(items):
        k = str(k)
        if k in ("sim", "model", "env", "robots", "_observables_ref", "parent") or k.startswith("__"): continue
        name = f"{prefix}.{k}"
        if isinstance(v, (bool, int, float, np.integer, np.floating, np.bool_)): out[name] = np.array(v, float)
        elif isinstance(v, np.ndarray):
            if v.dtype.kind in "fiub" and v.size < 50000: out[name] = v.astype(float).copy()
        elif isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float, np.integer, np.floating)) for x in v): out[name] = np.array(v, float)
        elif isinstance(v, dict) or (hasattr(v, "__dict__") and type(v).__module__.split(".")[0] in ("robosuite", "libero", "collections")):
            walk(v, name, out, depth + 1, seen)

def deep():
    out = {}; seen = {id(e.sim), id(e.sim.model)}
    walk(rob.controller, "ctrl", out, 0, set(seen)); walk(rob, "robot", out, 0, set(seen))
    walk(getattr(e, "_observables", {}), "obs", out, 0, set(seen))
    for k in ("timestep", "cur_time", "done", "model_timestep", "control_timestep"): out[f"env.{k}"] = np.array(float(getattr(e, k, np.nan)))
    d = e.sim.data
    for k in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "time", "mocap_pos", "mocap_quat", "qfrc_applied", "xfrc_applied", "userdata", "plugin_state"):
        try: out[f"data.{k}"] = np.array(getattr(d, k), float).copy()
        except Exception: pass
    out["obs_eef"] = task.eef()
    return out

def path(snap=None):
    rec = []
    if snap is None:
        task.reset(21); t = 0
        while t < T_BR: task.step(acts[t]); t += 1
        snap = task.snapshot()
    else:
        task.restore(snap); t = T_BR
    rec.append(deep())
    while t < T_END: task.step(acts[t]); t += 1; rec.append(deep())
    return rec, snap

A, snap = path(); B, _ = path(snap); C, _ = path(snap)
def cmp(X, Y, nm):
    print(f"\n==== {nm}")
    for i, (x, y) in enumerate(zip(X, Y)):
        diffs = []
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y: diffs.append((k, "한쪽만")); continue
            if x[k].shape != y[k].shape: diffs.append((k, "모양")); continue
            m = float(np.nanmax(np.abs(x[k] - y[k]))) if x[k].size else 0.0
            if m > 0: diffs.append((k, m))
        if diffs:
            phys = [d for d in diffs if d[0] in ("data.qpos", "data.qvel")]
            print(f" 스텝 {T_BR + i}: 다른 항목 {len(diffs)}개, 물리(qpos/qvel) {'다름 ' + str([f'{v:.1e}' for _, v in phys]) if phys else '같음'}")
            nonobs = [d for d in diffs if not d[0].startswith("obs.")]
            if i <= 1 or phys:
                for k, v in (nonobs[:25] if phys else diffs[:8]): print(f"     {k}: {v}")
                print(f"     (관측기 항목 {len(diffs) - len(nonobs)}개, 그 외 {len(nonobs)}개)")
            if phys: break
cmp(A, B, "A vs B"); cmp(B, C, "B vs C")
task.close()
