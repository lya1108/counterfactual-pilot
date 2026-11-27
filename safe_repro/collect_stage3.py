"""stage3_A 수집. collect_safe.py 의 모드 A 와 **같은 정책·같은 샘플링·같은 저장 형식**이고 대상 목록만 다르다.
규약은 PROTOCOL_stage3.md. 예측 점수는 계산하지 않고, 목록의 에피소드를 전부 돌린다.

    python safe_repro/collect_stage3.py --check     # 초기 상태 개수만 확인
    python safe_repro/collect_stage3.py             # 수집 (이어하기 가능)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
for p in ("xattn_detector", "safe_detector", "reward_guidance"): sys.path.insert(0, str(ROOT / p))
import jb; jb.enter()
from fasi.envs.libero_env import LiberoTask
from conditions import StateLogger, evaluate
from token_tap import TokenTap
from vla_setup import make_vla

BATCH = "stage3_A"; EXEC = 10
HOLDOUT = {("libero_goal", 2), ("libero_object", 0), ("libero_object", 6), ("libero_spatial", 9)}
TASKS = [(s, t) for s in ("libero_10", "libero_goal", "libero_object", "libero_spatial") for t in (0, 2, 4, 6, 9) if (s, t) not in HOLDOUT]
INITS = list(range(0, 30)) + list(range(40, 50))


def grasp_times(p):
    """첫 파지·놓침 시점 (diag_types.progress 와 같은 규칙). 결과 라벨은 쓰지 않는다."""
    names = [str(x) for x in p["object_names"]]; gi = [names.index(str(g)) for g in p["goal_objects"] if str(g) in names]
    held = p["obj_touch"] & ~p["obj_support"]; hg = held[:, gi].any(1) if gi else held.any(1); st = p["step"]
    if len(hg) < 3: return None, None
    run = np.convolve(hg.astype(int), np.ones(3, int), "valid") == 3
    if not run.any(): return None, None
    i0 = int(np.argmax(run)); first = int(st[i0]); later = ~hg[i0:]; lost = None
    if len(later) >= 10:
        r2 = np.convolve(later.astype(int), np.ones(10, int), "valid") == 10
        if r2.any(): lost = int(st[i0 + int(np.argmax(r2))]) + 10
    return first, lost


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = HERE / "data" / BATCH
    if args.check:
        for s, t in TASKS:
            task = LiberoTask(s, t); print(f"{s}/t{t}: 초기 상태 {len(task.init_states)}개", flush=True); task.close()
        return
    out.mkdir(parents=True, exist_ok=True); index = out / "episodes.jsonl"; done = set()
    if index.exists():
        for l in index.read_text().splitlines():
            if l.strip(): r = json.loads(l); done.add((r["suite"], r["task"], r["init"]))
    todo = [(s, t, i) for s, t in TASKS for i in INITS if (s, t, i) not in done]
    if args.limit: todo = todo[: args.limit]
    print(f"{BATCH}: {len(todo)} 에피소드 (이미 끝남 {len(done)}) -> {out}", flush=True)
    if not todo: return
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2)
    t_start, n, task, cur = time.time(), 0, None, None
    for suite, tid, init in todo:
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
            assert len(task.init_states) > max(INITS), f"{suite}/t{tid}: 초기 상태 {len(task.init_states)}개뿐 -- 중복이 생긴다"
        task.reset(init); log = StateLogger(task)
        call_step, suf_mean, pre_velocity, actions, raw_actions = [], [], [], [], []
        t, ok = 0, False
        while t < task.max_steps:
            ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
            b = vla.batch_for(ag, wr, task.state8(), task.language)
            g = torch.Generator().manual_seed(1000 * tid + 17 * init + t)
            noise = torch.randn((1, vla.C, vla.A), generator=g)
            tap.reset()
            env, xs = vla.denoise(b, noise, [], None, return_norm=True)
            a = env[0]
            pv = tap.pop(want_steps=("all",))["suf_all"].float().cpu().numpy()
            pre_velocity.append(pv.astype(np.float16)); suf_mean.append(pv.mean(axis=(0, 1)).astype(np.float32))
            actions.append(a.astype(np.float32)); raw_actions.append(xs[0].numpy().astype(np.float16)); call_step.append(t)
            for j in range(EXEC):
                task.step(a[j]); t += 1; log.record(t)
                if task.success(): ok = True; break
            if ok: break
        packed = log.pack(); _, onsets = evaluate(packed); steps = packed["step"]
        onset_steps = {c: (int(steps[v]) if v is not None else None) for c, v in onsets.items()}
        first_hold, lost = grasp_times(packed)
        name = f"{suite}_t{tid}_i{init}"
        np.savez(out / f"{name}.npz", call_step=np.asarray(call_step, np.int32), **packed,
                 pre_velocity=np.stack(pre_velocity), suf_mean=np.stack(suf_mean), actions=np.stack(actions), raw_actions=np.stack(raw_actions))
        rec = dict(suite=suite, task=tid, init=init, success=ok, n_steps=t, n_calls=len(call_step), language=task.language,
                   goal_names=[str(x) for x in packed["goal_names"]], object_names=[str(x) for x in packed["object_names"]],
                   goal_objects=[str(x) for x in packed["goal_objects"]], condition_onset_step=onset_steps,
                   first_hold_step=first_hold, lost_step=lost, npz=f"{name}.npz", exec_horizon=EXEC, n_samples=1,
                   noise_seed_rule="1000*task + 17*init + call_start_step", batch=BATCH)
        with open(index, "a") as fh: fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1; el = time.time() - t_start
        print(f"  [{n}/{len(todo)}] {name} {'S' if ok else 'F'} steps={t} ({el:.0f}s, {el/n:.1f}s/ep)", flush=True)
    if task is not None: task.close()
    tap.close()

if __name__ == "__main__":
    main()
