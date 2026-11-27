"""snapshot/restore 불일치 원인 진단. 정책 추론 없음: 저장된 실행 행동(청크당 앞 10개)만 넣는다. libero_env.py 는 읽기만 한다.
상태: libero_goal/t0 init 21 (stage3_A), 분기 시점 t=240 (파일럿 검증 상태 0). 출력 results_restore/.
경로  A = 복원 없이 끝까지 / B, C = t=240 에서 snapshot 후 restore 하고 같은 행동으로 계속.
지문(fingerprint) = MjData 의 모든 배열 + 컨트롤러·로봇·그리퍼·환경 객체의 숫자형 속성. A(분기 시점) 와 B·C(restore 직후)를 비교하고,
첫 물리 스텝 뒤(t=241) 에서도 비교한다.
"""
import os, sys, json
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
for p in (ROOT / "xattn_detector", ROOT / "safe_detector", ROOT / "reward_guidance"): sys.path.insert(0, str(p))
import jb; jb.enter()
from fasi.envs.libero_env import LiberoTask
OUT = HERE / "results_restore"; T_BR, T_END = 240, 300
z = np.load(HERE / "data/stage3_A/libero_goal_t0_i21.npz"); acts = np.concatenate([z["actions"][k, :10] for k in range(len(z["actions"]))]); st_eef = z["eef"]
task = LiberoTask("libero_goal", 0); e = task.e; rob = e.robots[0]

def numeric_attrs(obj, prefix, depth=0, seen=None):
    out = {}; seen = seen or set()
    if id(obj) in seen or depth > 1: return out
    seen.add(id(obj))
    for k, v in list(vars(obj).items()):
        if k.startswith("__"): continue
        try:
            if isinstance(v, (int, float, bool, np.integer, np.floating, np.bool_)): out[f"{prefix}.{k}"] = np.array(v, float)
            elif isinstance(v, np.ndarray) and v.dtype.kind in "fiub" and v.size < 100000: out[f"{prefix}.{k}"] = v.astype(float).copy()
            elif isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float, np.floating)) for x in v): out[f"{prefix}.{k}"] = np.array(v, float)
        except Exception: pass
    return out

def fingerprint():
    f = {}
    d = e.sim.data._data if hasattr(e.sim.data, "_data") else e.sim.data
    for k in dir(d):
        if k.startswith("_"): continue
        try: v = getattr(d, k)
        except Exception: continue
        if isinstance(v, np.ndarray) and v.dtype.kind in "fiub" and 0 < v.size < 200000: f[f"data.{k}"] = v.astype(float).copy()
        elif isinstance(v, (int, float, np.floating)): f[f"data.{k}"] = np.array(v, float)
    f.update(numeric_attrs(rob.controller, "ctrl")); f.update(numeric_attrs(rob, "robot"))
    for nm in ("gripper", "gripper_controller"):
        g = getattr(rob, nm, None)
        if isinstance(g, dict): [f.update(numeric_attrs(x, f"{nm}[{k}]")) for k, x in g.items()]
        elif g is not None: f.update(numeric_attrs(g, nm))
    f.update(numeric_attrs(e, "env"))
    return f

def diff(a, b, tol=0.0):
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b: out.append((k, "한쪽만 있음")); continue
        if a[k].shape != b[k].shape: out.append((k, f"모양 {a[k].shape} vs {b[k].shape}")); continue
        m = float(np.nanmax(np.abs(a[k] - b[k]))) if a[k].size else 0.0
        if m > tol: out.append((k, m))
    return out

def run(from_snap=None, restore_fn=None, record_fp=False):
    if from_snap is None:
        task.reset(21); t = 0; eef = []
        while t < T_BR: task.step(acts[t]); t += 1; eef.append(task.eef().copy())
        fp0 = fingerprint(); snap = task.snapshot()
    else:
        (restore_fn or task.restore)(from_snap); t = T_BR; eef = []; fp0 = fingerprint(); snap = from_snap
    task.step(acts[t]); t += 1; eef.append(task.eef().copy()); fp1 = fingerprint()
    while t < T_END: task.step(acts[t]); t += 1; eef.append(task.eef().copy())
    return np.array(eef), fp0, fp1, snap

if __name__ == "__main__":
    import pickle
    eA, fA0, fA1, snap = run()
    pre = eA[:T_BR]; print(f"[A] 복원 없음: 저장 eef 와 최대 차 (0~{T_BR}) {np.abs(pre - st_eef[:T_BR]).max():.1e} m, ({T_BR}~{T_END}) {np.abs(eA[T_BR:] - st_eef[T_BR:T_END]).max():.1e} m")
    eB, fB0, fB1, _ = run(snap); eC, fC0, fC1, _ = run(snap)
    def first_div(x, y, tol=1e-9):
        d = np.abs(x - y).max(1); i = np.where(d > tol)[0]; return (int(i[0]) + T_BR + 1 if len(i) else None), float(d.max())
    for nm, ee in (("B", eB), ("C", eC)):
        fd, mx = first_div(eA[T_BR:], ee); print(f"[{nm}] restore 후: A 와 첫 불일치 스텝 {fd}, 최대 차 {mx:.2e} m")
    fd, mx = first_div(eB, eC); print(f"[B vs C] 첫 불일치 스텝 {fd}, 최대 차 {mx:.2e} m")
    res = {}
    for nm, a, b in (("A0 vs B0 (restore 직후)", fA0, fB0), ("B0 vs C0", fB0, fC0), ("A1 vs B1 (첫 스텝 뒤)", fA1, fB1), ("B1 vs C1", fB1, fC1)):
        dd = diff(a, b); res[nm] = [(k, v if isinstance(v, str) else float(v)) for k, v in dd]
        print(f"\n== {nm}: 다른 항목 {len(dd)}개"); [print(f"   {k}: {v}") for k, v in dd[:60]]
    json.dump(res, open(OUT / "fingerprint_diff.json", "w"), ensure_ascii=False, indent=1)
    pickle.dump(dict(snap=snap), open(OUT / "snap.pkl", "wb"))
    task.close()
