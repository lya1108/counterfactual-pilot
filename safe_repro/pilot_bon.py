"""헛파지 위험 상태 Best-of-4 파일럿. 정책·샘플링 설정 불변(노이즈 스케일 1, Euler 10스텝, batch=1, 수집과 같은 TokenTap).
상태: results_pilot/selected_states.csv (pilot_select.py, 온라인 규칙). 첫 파지 성공까지만 판정한다(최종 성공 롤아웃 없음).

절차 (상태마다)
  1 재생: 같은 init·같은 시드 규칙으로 발동 호출 직전까지 실행. 저장 eef 와 최대 차 <=1mm, 매 호출 행동이 저장 행동과 같은지 확인.
  2 발동 호출 관측에서 후보 4개 생성(batch=1 로 하나씩). 후보 0 = 기존 시드(1000*tid+17*init+t). 후보 s>=1 = 기존 시드 + 1_000_003*s.
    후보 0 이 저장 행동과 같은지 확인. 그 뒤 snapshot.
  3 후보마다 restore 후 실행. 조건 i: 후보의 앞 10스텝만 바꾸고 이후는 기존 시드 규칙. 조건 ii: 이후 호출도 시드에 +1_000_003*s 유지.
    (후보 0 은 두 조건이 같으므로 한 번만)
  4 판정(type_events.py 와 같은 규칙): 발동 뒤 첫 '닫힘' 명령 시작 t_c 부터 40스텝 안에 물체가 들림(접촉&받침없음 3스텝) 후
    15스텝 안에 접촉이 10스텝 연속 끊기지 않으면 정상파지. 들렸다 끊기면 닫는중이탈, 접촉 비율<20% 빈손, 그 외 접촉만.
    발동 뒤 120스텝 안에 닫힘이 없으면 '닫힘없음'.
  5 후보 0(조건 i) 의 eef 를 저장 궤적과 비교(<=1mm), 판정이 저장 결과와 같은지 확인. 다르면 그 상태 제외.
검증 단계(--phase validate, 상태 0~2)에서는 후보 0 분기를 두 번 돌려 restore 정확성(두 실행이 같은지)도 본다.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
for p in (ROOT / "xattn_detector", ROOT / "safe_detector", ROOT / "reward_guidance"): sys.path.insert(0, str(p))
import jb  # noqa
jb.enter()
from fasi.envs.libero_env import LiberoTask  # noqa
from conditions import StateLogger  # noqa
from token_tap import TokenTap  # noqa
from vla_setup import make_vla  # noqa
OUT = HERE / "results_pilot"; OFF = 1_000_003; TOL = 1e-3; W_CLOSE = 120

def judge(g, T, H, t0):
    """g: 실행된 그리퍼 명령(스텝별), T/H: 접촉·들림 (스텝, 물체). 인덱스는 분기 시작 기준. -> (결과, 닫힘 인덱스)"""
    n = len(g); prev = -1.0 if t0 is None else t0
    on = [i for i in range(n) if g[i] > 0 and (g[i - 1] if i > 0 else prev) <= 0]
    if not on: return "닫힘없음", None
    t = on[0]; en = next((u for u in range(t, n) if g[u] <= 0), n); est = None
    for u in range(t, min(en, t + 40)):
        if u + 3 <= n:
            hh = np.where(H[u:u + 3].all(0))[0]
            if len(hh): est = (u, int(hh[0])); break
    if est:
        u, o = est; lost = next((v for v in range(u, min(u + 15, n - 10)) if not T[v:v + 10, o].any()), None)
        return ("닫는중이탈" if lost is not None else "정상파지"), t
    tw = T[t + 5:min(en, t + 40)].any(1)
    return ("빈손" if len(tw) == 0 or tw.mean() < 0.2 else "접촉만"), t

def policy(vla, tap, task, seed):
    ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
    b = vla.batch_for(ag, wr, task.state8(), task.language)
    noise = torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)); tap.reset()
    env, xs = vla.denoise(b, noise, [], None, return_norm=True); tap.pop(want_steps=("all",)); return env[0]

def branch(vla, tap, task, snap, first_chunk, tid, init, t_trig, off):
    task.restore(snap); log = StateLogger(task); g, t, a, closed_at = [], t_trig, first_chunk, None; done = False
    while t < task.max_steps:
        for j in range(10):
            task.step(a[j]); g.append(float(a[j][6])); t += 1; log.record(t)
            if task.success(): done = True; break
        if done: break
        on = [i for i in range(1, len(g)) if g[i] > 0 and g[i - 1] <= 0] + ([0] if g and g[0] > 0 else [])
        if on and t - (t_trig + min(on)) >= 66: break
        if not on and t - t_trig >= W_CLOSE: break
        a = policy(vla, tap, task, 1000 * tid + 17 * init + t + off)
    p = log.pack(); T = p["obj_touch"]; H = T & ~p["obj_support"]
    res, tc = judge(np.array(g), T, H, -1.0)
    if done and res != "정상파지" and H.any(): res = "정상파지(성공종료)"
    return dict(result=res, t_close=None if tc is None else t_trig + tc, eef=p["eef"], steps=p["step"], success_end=done)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["validate", "full"], required=True); args = ap.parse_args()
    S = pd.read_csv(OUT / "selected_states.csv"); idx = range(0, 3) if args.phase == "validate" else range(3, len(S))
    rnd = np.random.default_rng(7).integers(0, 4, len(S))          # Random-of-4 선택, 실행 전에 고정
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
        for k in range(kt):                                   # 1 재생
            a = policy(vla, tap, task, 1000 * tid + 17 * init + t); act_dev = max(act_dev, float(np.abs(a - st_act[k]).max()))
            for j in range(10): task.step(a[j]); t += 1; eef.append(task.eef().copy())
        rep_dev = float(np.abs(np.array(eef) - st_eef[:len(eef)]).max()) if eef else 0.0
        cands = [policy(vla, tap, task, 1000 * tid + 17 * init + t + OFF * s) for s in range(4)]   # 2 후보
        c0_dev = float(np.abs(cands[0] - st_act[kt]).max()); snap = task.snapshot()
        X10 = np.stack([c[:10, :6].ravel() for c in cands]); X50 = np.stack([c[:, :6].ravel() for c in cands])
        pd10 = [float(np.linalg.norm(X10[a_] - X10[b_])) for a_ in range(4) for b_ in range(a_ + 1, 4)]
        pd50 = [float(np.linalg.norm(X50[a_] - X50[b_])) for a_ in range(4) for b_ in range(a_ + 1, 4)]
        close_idx = [int(np.argmax(c[:, 6] > 0)) if (c[:, 6] > 0).any() else -1 for c in cands]
        res = {}
        for s in range(4):                                    # 3 분기
            for cond, off in (("i", 0), ("ii", OFF * s)):
                if s == 0 and cond == "ii": res[(s, cond)] = res[(0, "i")]; continue
                b = branch(vla, tap, task, snap, cands[s], tid, init, t, off); res[(s, cond)] = b
        b0 = res[(0, "i")]; n_ = min(len(b0["eef"]), len(st_eef) - t)
        base_dev = float(np.abs(b0["eef"][:n_] - st_eef[t:t + n_]).max()) if n_ > 0 else 0.0
        restore_dev = None
        if args.phase == "validate":
            b0b = branch(vla, tap, task, snap, cands[0], tid, init, t, 0); m = min(len(b0b["eef"]), len(b0["eef"]))
            restore_dev = float(np.abs(b0b["eef"][:m] - b0["eef"][:m]).max()); restore_same = b0b["result"] == b0["result"]
        stored = r.first_grasp_result
        ok_rep = rep_dev <= TOL and act_dev < 1e-4 and c0_dev < 1e-4
        ok_base = base_dev <= TOL and b0["result"].startswith(stored if stored != "닫힘없음" else "닫힘없음")
        rec = dict(i=i, task=r.task, init=init, k_trig=kt, t_trig=t, score=float(r.score), th=float(r.th), stored_first_grasp=stored,
                   replay_eef_dev=rep_dev, replay_act_dev=act_dev, cand0_act_dev=c0_dev, base_eef_dev=base_dev, restore_dev=restore_dev,
                   ok_replay=bool(ok_rep), ok_base=bool(ok_base), excluded=not (ok_rep and ok_base),
                   pair_L2_first10=pd10, pair_L2_chunk50=pd50, plan_close_idx=close_idx,
                   results={f"{s}{c}": res[(s, c)]["result"] for s in range(4) for c in ("i", "ii")},
                   t_close={f"{s}{c}": res[(s, c)]["t_close"] for s in range(4) for c in ("i", "ii")}, random_pick=int(rnd[i]), sec=round(time.time() - t0, 1))
        with open(fout, "a") as fh: fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}] {r.task} i{init} k{kt}: 재생 eef {rep_dev:.1e} m, 행동 {act_dev:.1e}, 후보0 {c0_dev:.1e} | 기본 재현 eef {base_dev:.1e} m "
              f"({b0['result']} vs 저장 {stored}) | restore {restore_dev} | 결과 {rec['results']} | 후보 L2(앞10) {np.median(pd10):.3f} | {rec['sec']}s", flush=True)
        if args.phase == "validate" and (rec["excluded"] or (restore_dev is not None and (restore_dev > TOL or not restore_same))):
            print(f"STOP: 검증 상태 {i} 에서 재생/복원/기본 재현 실패 -> 전체 중단", flush=True); break
    if task is not None: task.close()
    tap.close()

if __name__ == "__main__":
    main()
