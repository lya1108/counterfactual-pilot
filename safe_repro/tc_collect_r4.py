"""Trajectory-conditioned Failure Predictor 분기 데이터 수집 -- r4: 분기 전 구간을 저장 행동 개루프 재생으로. 출력 results_tc_r4/.
tc_collect_r3.py 와 같되 (사용자 승인 2026-11-22):
  - 분기 전 구간은 정책 대신 저장 행동(각 청크 앞 10스텝)을 그대로 재생 (물리 결정적)
  - 분기 시점 후보0 첫 청크가 저장 행동과 정확히 같을 때까지 최대 10회 (reset+재생) 재시도, 실패 시 상태 제외·사유 기록, 재시도 횟수 기록
  - 고정물 위치가 reset 마다 무작위인 libero_10/t9, libero_spatial/t4 제외
  - --phase check20: r3 유효 20개 상태에서 새 방식으로 만든 후보 8개가 r3 저장 후보와 정확히 같은지만 확인(롤아웃 없음)
--- 이하 r3 설명 ---
tc_collect.py 와 같은 상태 풀·시드 규칙·LOTO 헤드·롤아웃/판정. 렌더 설정은 기존 평가 조건(MSAA 4) 그대로.
배경: 손목 카메라 MSAA 렌더가 같은 sim 상태에서도 비결정적(1~2 레벨, 소수 픽셀) -> 분기 이후 정책 경로가 갈라질 수 있음.
  물리·정책·정면 카메라는 결정적임을 확인. 그래서 후보마다 같은 시드로 R번 실행해 잡음 분산을 함께 기록한다.
점검(결정적이어야 하는 것, 실패 시 중단):
  (a) 재생 행동 = 저장(정확히), eef<=1mm   (b) 후보0 첫 청크 = 저장 행동(정확히)
  (r) 매 restore2 직후 sim 상태·warmstart·관측이 스냅샷과 정확히 같음
기록만(렌더 잡음 영향): 후보0 반복별 +10/+20/+30 점수 vs 기존 LOTO 점수 차, 후보0 반복별 첫 파지 vs 저장 판정.
+20/+30 점수는 후보 이후의 정책 행동 영향이 섞인다.
"""
from __future__ import annotations
import argparse, json, time
import numpy as np, pandas as pd, torch
import tc_collect as TC
from tc_collect import HERE, P2, snapshot2, restore2, LiberoTask, StateLogger, TokenTap, make_vla, N_CAND, OFF, TOL, dev
R = 3
OUT = HERE / "results_tc_r4"; OUT.mkdir(exist_ok=True)
R3 = HERE / "results_tc_r3"; EXCL_TASKS = {"libero_10/t9", "libero_spatial/t4"}; MAX_TRY = 10

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["check20", "smoke", "full"], required=True); args = ap.parse_args()
    S = TC.build_pool(); H = TC.build_heads(); LO = pd.read_csv(HERE / "results_diag/loto1000_scores.csv")
    def ours(t, x):
        h = H[t]; return float(((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + h["b"])
    ST = pd.read_csv(R3 / "state_status.csv"); valid20 = list(ST[ST.status == "사용 가능(수집 완료)"].order)
    todo = [int(o) for o in S.order if S.iloc[int(o)].task not in EXCL_TASKS and int(o) not in valid20]
    idx = valid20 if args.phase == "check20" else (todo[:3] if args.phase == "smoke" else todo)
    sub = OUT / args.phase; sub.mkdir(exist_ok=True); fout = sub / "states.jsonl"
    print(f"[{args.phase}] 대상 {len(idx)}개 (제외 과제 {sorted(EXCL_TASKS)}, r3 유효 {len(valid20)}개 유지)", flush=True)
    done = {json.loads(l)["order"] for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None

    def gen(seed):
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        bb = vla.batch_for(ag, wr, task.state8(), task.language); tap.reset()
        env, _ = vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
        pv = tap.pop(want_steps=("all",))["suf_all"].float().cpu().numpy(); return env[0], pv.mean(axis=(0, 1)).astype(np.float32)

    def rollout(tname, first_chunk, tid, init, t_start):
        """tc_collect.rollout 과 같은 실행·종료·판정"""
        log = StateLogger(task); g, t, a = [], t_start, first_chunk; done_ = False; acts, hashes, calls = [first_chunk], [], []
        while t < task.max_steps:
            for j in range(10):
                task.step(a[j]); g.append(float(a[j][6])); t += 1; log.record(t); hashes.append(P2.ohash(task.obs))
                if task.success(): done_ = True; break
            if done_: break
            fa = P2.first_anchor(g)
            if fa is not None and t - (t_start + fa) >= 66: break
            if fa is None and t - t_start >= P2.W_CLOSE: break
            a, x = gen(1000 * tid + 17 * init + t); acts.append(a); calls.append(dict(t=t, score=ours(tname, x), x=x, eef=task.eef().copy()))
        p = log.pack(); T = p["obj_touch"]; Hh = T & ~p["obj_support"]
        res, tc = P2.judge2(np.array(g), T, Hh)
        if done_ and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
        return dict(result=res, t_close=None if tc is None else t_start + tc, eef=p["eef"], acts=acts, hashes=hashes, calls=calls, success_end=done_)

    def restore_exact(snap):
        restore2(task, snap); e = task.e
        return bool(np.array_equal(np.asarray(task.env.get_sim_state()), snap["state"]) and np.array_equal(e.sim.data.qacc_warmstart, snap["warm"])
                    and all(np.array_equal(task.obs[k], snap["obs"][k]) for k in snap["obs"]))

    for o in idx:
        if o in done: continue
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); t0 = time.time()
        z = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); st_eef, st_act = z["eef"], z["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        tries = 0; c0_dev = None; dev_hist = []
        while tries < MAX_TRY:
            tries += 1; task.reset(init); t = 0; eef = []
            for k in range(kt):
                for j in range(10): task.step(st_act[k, j]); t += 1; eef.append(task.eef().copy())
            rep_dev = float(np.abs(np.array(eef) - st_eef[:len(eef)]).max()) if eef else 0.0
            c0 = gen(1000 * tid + 17 * init + t); c0_dev = float(np.abs(c0[0] - st_act[kt]).max()); dev_hist.append(c0_dev)
            if c0_dev == 0.0: break
        act_dev = 0.0; replay_ok = rep_dev <= TOL
        if c0_dev != 0.0 or not replay_ok:
            ex = dict(order=o, task=r.task, init=init, k=kt, excluded=True, tries=tries, cand0_dev_per_try=dev_hist, replay_eef_dev=rep_dev,
                      reason=f"{MAX_TRY}회 재시도 내 후보0 첫 행동 정확 일치 없음" if c0_dev != 0.0 else "저장 행동 재생 eef 불일치")
            open(sub / "excluded.jsonl", "a").write(json.dumps(ex, ensure_ascii=False) + "\n"); print(f"[o{o}] 제외: {ex['reason']} (시도 {tries}, 차 {np.round(dev_hist, 4).tolist()})", flush=True); continue
        C = [c0] + [gen(1000 * tid + 17 * init + t + OFF * s) for s in range(1, N_CAND)]
        if args.phase == "check20":
            old = np.load(R3 / "full" / f"o{o:03d}.npz"); same = bool(np.array_equal(np.stack([c[0] for c in C]).astype(np.float32), old["cand_chunk"]) and np.array_equal(np.stack([c[1] for c in C]), old["cand_latent"]))
            rec = dict(order=o, task=r.task, init=init, k=kt, tries=tries, replay_eef_dev=rep_dev, cand_chunk_latent_identical_to_r3=same)
            open(fout, "a").write(json.dumps(rec, ensure_ascii=False) + "\n"); print(f"[o{o}] 시도 {tries}, r3 후보 8개·latent 와 정확히 같음: {same}", flush=True); continue
        snap = snapshot2(task)
        B = [[None] * R for _ in range(N_CAND)]; rest_ok = True
        for s in range(N_CAND):
            for q in range(R):
                rest_ok &= restore_exact(snap); B[s][q] = rollout(r.task, C[s][0], tid, init, t)
        chk = dict(replay=replay_ok, cand0_action=c0_dev == 0.0, restore_exact=rest_ok)
        ref = [LO[(LO.task == r.task) & (LO.init == init) & (LO.k == kt + 1 + j)].score for j in range(3)]
        c0_sd = [[abs(c["score"] - q_.iloc[0]) for c, q_ in zip(B[0][q]["calls"][:3], ref) if len(q_)] for q in range(R)]
        n_b = len(B[0][0]["eef"]); gs = np.concatenate([st_act[k, :10, 6] for k in range(len(st_act))])[t:t + n_b]; Ts = z["obj_touch"][t:t + n_b]
        stored, _ = P2.judge2(gs, Ts, Ts & ~z["obj_support"][t:t + n_b])
        info = dict(cand0_action_dev=c0_dev, cand0_future_score_diff_per_rep=c0_sd, cand0_rep_matches_stored=[bool(d) and max(d) < 1e-4 for d in c0_sd],
                    stored_first_grasp_same_window=stored, cand0_grasp_per_rep=[B[0][q]["result"] for q in range(R)])
        nan3 = lambda b_, key, n: np.stack([b_["calls"][j][key] if j < len(b_["calls"]) else np.full(n, np.nan, np.float32) for j in range(3)])
        np.savez_compressed(sub / f"o{o:03d}.npz", cand_chunk=np.stack([c[0] for c in C]).astype(np.float32), cand_latent=np.stack([c[1] for c in C]),
                            fut_latent=np.stack([[nan3(B[s][q], "x", 1024) for q in range(R)] for s in range(N_CAND)]).astype(np.float32),
                            fut_eef=np.stack([[nan3(B[s][q], "eef", 3) for q in range(R)] for s in range(N_CAND)]))
        fs = lambda b_: [c["score"] for c in b_["calls"][:3]]
        same_path = [[P2.same(B[s][0], B[s][q])["act_max"] == 0.0 and len(B[s][0]["acts"]) == len(B[s][q]["acts"]) for q in range(1, R)] for s in range(N_CAND)]
        rec = dict(order=o, task=r.task, init=init, k=kt, t=t, trigger=bool(r.trigger), R=R, tries=tries, cand0_dev_per_try=dev_hist, prefix='stored_actions_openloop', replay_ok=replay_ok, replay_eef_dev=rep_dev, replay_act_dev=act_dev,
                   checks=chk, **info, cand_score_now=[ours(r.task, c[1]) for c in C],
                   fut_score=[[fs(B[s][q]) for q in range(R)] for s in range(N_CAND)],
                   fut_score_all=[[[(c["t"], c["score"]) for c in B[s][q]["calls"]] for q in range(R)] for s in range(N_CAND)],
                   result=[[B[s][q]["result"] for q in range(R)] for s in range(N_CAND)], t_close=[[B[s][q]["t_close"] for q in range(R)] for s in range(N_CAND)],
                   success_end=[[B[s][q]["success_end"] for q in range(R)] for s in range(N_CAND)], rep_same_actions=same_path,
                   pair_L2_first10=[float(np.linalg.norm(C[a_][0][:10, :6] - C[b_][0][:10, :6])) for a_ in range(N_CAND) for b_ in range(a_ + 1, N_CAND)], sec=round(time.time() - t0, 1))
        open(fout, "a").write(json.dumps(rec, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")
        n_same = sum(all(x) for x in same_path)
        print(f"[o{o}] {r.task} i{init} k{kt} 시도 {tries} | 점검 {chk} | 후보0 반복 점수차 {np.round([max(d) if d else np.nan for d in c0_sd], 4)} 첫파지 {info['cand0_grasp_per_rep']} (저장 {stored})"
              f" | 반복 3회 행동 동일 후보 {n_same}/{N_CAND} | {rec['sec']}s", flush=True)
        if not chk["restore_exact"] or (replay_ok and not chk["cand0_action"]) or (args.phase == "smoke" and not all(chk.values())):
            print(f"STOP: o{o} 점검 실패 -> 즉시 중단", flush=True); break
    if task is not None: task.close()
    tap.close()

if __name__ == "__main__":
    main()
