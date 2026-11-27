"""Trajectory-conditioned Failure Predictor 용 분기 데이터 수집. 기존 파일은 읽기만 한다. 출력 results_tc/.
상태 풀(기본안): 1,000 에피소드 중 '아직 닫지 않았고 계획 청크가 10~19 스텝 뒤 처음 닫는' 호출이 있는 에피소드에서 1개씩.
  트리거(Ours>θ, results_pilot/trigger_all.csv) 156개 전부 + 비트리거 에피소드에서 무작위 적격 호출 1개(과제 균형, 합계 300). 순서는 시드 고정.
상태마다: 같은 시드로 재생 -> 후보 8개(시드 base+OFF*s, pilot 과 같음) 생성·latent(suf_mean) 저장 -> snapshot2 ->
  후보마다 restore2 후 앞 10스텝 실행, 이후 기존 정책(시드 1000*tid+17*init+t). 이후 각 호출의 latent 로 기존 Ours(LOTO 헤드) 점수 기록
  (+10,+20,+30 = 발동 뒤 첫·둘째·셋째 호출). 첫 파지 판정(judge2) 창이 끝날 때까지 실행 -> 모든 후보에 실제 첫 파지 결과.
  +20/+30 점수는 후보 이후의 정책 행동 영향이 섞인다.
점검: (a) 재생 행동이 저장과 같고 eef<=1mm 인지(아니면 '재생 불일치'로 표시하고 포함, 저장 비교 점검만 생략)
      (b) 후보0 = 저장 행동 (c) 후보0 경로 +10/+20/+30 점수 = 기존 LOTO 점수 (d) 복원 경로 = 복원 없는 연속 경로 (e) 후보0 첫 파지 = 저장 판정(같은 창)
      (d) 실패(행동 또는 eef 차이) 시 즉시 중단. 관측 해시 차이는 restore_obs_diff_steps 로 기록만.
      (d) 실패 시 즉시 중단. smoke 단계는 (b)(c)(e) 실패도 중단.
"""
from __future__ import annotations
import argparse, json, os, sys, time, pickle
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", ROOT / "xattn_detector", ROOT / "safe_detector", ROOT / "reward_guidance"): sys.path.insert(0, str(p))
import pilot_bon as PB, pilot_bon2 as P2
import pre_improve as PI
from restore_fix import snapshot2, restore2
from fasi.envs.libero_env import LiberoTask
from conditions import StateLogger
from token_tap import TokenTap
from vla_setup import make_vla
OUT = HERE / "results_tc"; OUT.mkdir(exist_ok=True); N_CAND = 8; OFF, TOL = PB.OFF, PB.TOL; dev = "cuda"; N_STATES = 300

def build_pool():
    f = OUT / "state_pool.csv"
    if f.exists(): return pd.read_csv(f)
    C = pickle.load(open(HERE / "results_detect/episodes_cache.pkl", "rb")); T = pd.read_csv(HERE / "results_pilot/trigger_all.csv")
    src = {}
    for s in ("stage2_A", "stage3_A"):
        for l in (HERE / "data" / s / "episodes.jsonl").read_text().splitlines():
            if l.strip(): j = json.loads(l); src[(f"{j['suite']}/t{j['task']}", j["init"])] = (s, j["npz"])
    rng = np.random.default_rng(2027); rows = []
    for key, e in sorted(C.items()):
        g, st, cs = e["g"], e["st"], e["cs"]; on = [i for i in range(1, len(g)) if g[i] > 0 and g[i - 1] <= 0]; tc = int(st[on[0]]) if on else 10**9
        act = np.load(HERE / "data" / src[key][0] / src[key][1])["actions"]; ks = []
        for k, c in enumerate(cs):
            if c >= tc: break
            cl = np.where(act[k, :, 6] > 0)[0]
            if len(cl) and 10 <= cl[0] < 20: ks.append(k)
        tr = T[(T.task == key[0]) & (T.init == key[1])].iloc[0]
        if not ks: continue
        if tr.triggered: k = int(tr.k_trig); trig = True
        else: k = int(rng.choice(ks)); trig = False
        rows.append(dict(task=key[0], init=key[1], src=src[key][0], k=k, trigger=trig, th=float(tr.th), stored_first_grasp_fullep=tr.first_grasp_result, success=int(tr.success)))
    P = pd.DataFrame(rows); trig = P[P.trigger]; non = P[~P.trigger]
    need = N_STATES - len(trig); per = {t: list(rng.permutation(g.index.values)) for t, g in non.groupby("task")}; pick = []
    while len(pick) < need and any(per.values()):
        for t in sorted(per):
            if per[t] and len(pick) < need: pick.append(per[t].pop(0))
    S = pd.concat([trig, non.loc[pick]]); S = S.iloc[rng.permutation(len(S))].reset_index(drop=True); S.insert(0, "order", range(len(S)))
    S.to_csv(f, index=False); print(f"상태 풀: 적격 에피소드 {len(P)} (트리거 {len(trig)}) -> 선정 {len(S)}", flush=True); return S

def build_heads():
    f = OUT / "ours_loto_heads.npz"
    if f.exists(): z = np.load(f, allow_pickle=True); return z["heads"].item()
    eps = []
    for src in ("stage2_A", "stage3_A"):
        for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l); eps.append(dict(task=f"{r['suite']}/t{r['task']}", init=r["init"], fail=int(not r["success"]), x=np.load(HERE / "data" / src / r["npz"])["suf_mean"].astype(np.float32)))
    LO = pd.read_csv(HERE / "results_diag/loto1000_scores.csv"); H = {}
    for t in sorted({e["task"] for e in eps}):
        tr = [e for e in eps if e["task"] != t]; te = [e for e in eps if e["task"] == t]
        A = np.concatenate([e["x"] for e in tr]); mu, sd = A.mean(0), A.std(0) + 1e-6
        y = np.concatenate([np.full(len(e["x"]), float(e["fail"]), np.float32) for e in tr])
        net = PI.fit_linear((A - mu) / sd, y, np.ones(len(A), np.float32), 1.0, 0, dev)
        W = net.weight.detach().cpu().numpy()[0].astype(np.float64); b = float(net.bias.detach().cpu().numpy()[0])
        with torch.no_grad(): s = np.concatenate([net(torch.from_numpy((e["x"] - mu) / sd).to(dev))[:, 0].cpu().numpy() for e in te])
        ref = LO[LO.task == t].sort_values(["init", "k"]); mine = pd.DataFrame([(e["init"], k) for e in te for k in range(len(e["x"]))], columns=["init", "k"]).assign(s=s).sort_values(["init", "k"])
        d = float(np.abs(mine.s.values - ref.score.values).max()); print(f"[헤드] {t}: 기존 LOTO 점수와 최대 차 {d:.2e}", flush=True); assert d < 1e-3
        H[t] = dict(W=W, b=b, mu=mu.astype(np.float64), sd=sd.astype(np.float64), net=net)
    np.savez(f, heads=np.array({t: {k: v for k, v in h.items() if k != "net"} for t, h in H.items()}, dtype=object)); return H

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["smoke", "full"], required=True); args = ap.parse_args()
    S = build_pool(); H = build_heads(); LO = pd.read_csv(HERE / "results_diag/loto1000_scores.csv")
    def ours(t, x):  # 기존 LOTO 헤드 (verify: cand_score 와 같은 Linear)
        h = H[t]
        if "net" in h:
            with torch.no_grad(): return float(h["net"](torch.from_numpy(((x - h["mu"]) / h["sd"]).astype(np.float32))[None].to(dev))[0, 0])
        return float(((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + h["b"])
    if args.phase == "smoke":
        P3 = {(r["task"], r["init"]) for r in map(json.loads, (HERE / "results_pilot3/pilot_results.jsonl").read_text().splitlines()) if r["status"] == "평가"}
        a = S[[((t, i) in P3) for t, i in zip(S.task, S.init)]].head(2); b = S[~S.trigger].head(1); idx = list(a.order) + list(b.order); sub = OUT / "smoke"
    else:
        idx = list(S.order); sub = OUT / "full"
    sub.mkdir(exist_ok=True); fout = sub / "states.jsonl"
    done = {json.loads(l)["order"] for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None

    def gen(seed):
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        bb = vla.batch_for(ag, wr, task.state8(), task.language); tap.reset()
        env, _ = vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
        pv = tap.pop(want_steps=("all",))["suf_all"].float().cpu().numpy(); return env[0], pv.mean(axis=(0, 1)).astype(np.float32)

    def rollout(tname, first_chunk, tid, init, t_start):
        """P2.rollout 과 같은 실행·종료·판정. 이후 각 정책 호출의 latent·Ours 점수를 기록"""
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

    for o in idx:
        if o in done: continue
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); t0 = time.time()
        z = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); st_eef, st_act = z["eef"], z["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        task.reset(init); t = 0; eef = []; act_dev = 0.0
        for k in range(kt):
            a, _ = gen(1000 * tid + 17 * init + t); act_dev = max(act_dev, float(np.abs(a - st_act[k]).max()))
            for j in range(10): task.step(a[j]); t += 1; eef.append(task.eef().copy())
        rep_dev = float(np.abs(np.array(eef) - st_eef[:len(eef)]).max()) if eef else 0.0
        C = [gen(1000 * tid + 17 * init + t + OFF * s) for s in range(N_CAND)]; replay_ok = rep_dev <= TOL and act_dev == 0.0
        c0_dev = float(np.abs(C[0][0] - st_act[kt]).max()); snap = snapshot2(task)
        cont = rollout(r.task, C[0][0], tid, init, t); B = []
        for s in range(N_CAND):
            restore2(task, snap); B.append(rollout(r.task, C[s][0], tid, init, t))
        vs = P2.same(cont, B[0]); n_img = sum(h1 != h2 for h1, h2 in zip(cont["hashes"], B[0]["hashes"]))
        # 점검 기준(사용자 선택 1번): 행동·물리(eef) 동일하면 통과. 관측(영상) 차이는 기록만 한다(렌더러 이력에 따른 1픽셀 반올림 차이 진단됨).
        chk = dict(restore=vs["act_max"] == 0.0 and vs["eef_max"] == 0.0 and len(cont["acts"]) == len(B[0]["acts"]))
        if replay_ok:
            fut = [c["score"] for c in B[0]["calls"][:3]]; ref = [LO[(LO.task == r.task) & (LO.init == init) & (LO.k == kt + 1 + j)].score for j in range(len(fut))]
            sd_ = [abs(f - q.iloc[0]) for f, q in zip(fut, ref) if len(q)]; chk["cand0_action"] = c0_dev == 0.0; chk["cand0_future_score"] = bool(sd_) and max(sd_) < 1e-4
            n_b = len(B[0]["eef"]); gs = np.concatenate([st_act[k, :10, 6] for k in range(len(st_act))])[t:t + n_b]; Ts = z["obj_touch"][t:t + n_b]
            stored, _ = P2.judge2(gs, Ts, Ts & ~z["obj_support"][t:t + n_b]); chk["cand0_grasp"] = B[0]["result"] == stored or (B[0]["result"].startswith("정상파지") and stored.startswith("정상파지"))
            chk_info = dict(cand0_action_dev=c0_dev, cand0_future_score_diff=sd_, stored_first_grasp_same_window=stored)
        else: chk_info = dict(note="재생 불일치: 저장 비교 점검 생략")
        np.savez_compressed(sub / f"o{o:03d}.npz", cand_chunk=np.stack([c[0] for c in C]).astype(np.float32), cand_latent=np.stack([c[1] for c in C]),
                            fut_latent=np.stack([np.stack([b_["calls"][j]["x"] if j < len(b_["calls"]) else np.full(1024, np.nan, np.float32) for j in range(3)]) for b_ in B]),
                            fut_eef=np.stack([np.stack([b_["calls"][j]["eef"] if j < len(b_["calls"]) else np.full(3, np.nan) for j in range(3)]) for b_ in B]))
        rec = dict(order=o, task=r.task, init=init, k=kt, t=t, trigger=bool(r.trigger), replay_ok=replay_ok, replay_eef_dev=rep_dev, replay_act_dev=act_dev, checks=chk, restore_obs_same=vs["obs_same"], restore_obs_diff_steps=int(n_img), **chk_info,
                   cand_score_now=[ours(r.task, c[1]) for c in C],
                   fut_score=[[c["score"] for c in b_["calls"][:3]] for b_ in B], fut_score_all=[[(c["t"], c["score"]) for c in b_["calls"]] for b_ in B],
                   result=[b_["result"] for b_ in B], t_close=[b_["t_close"] for b_ in B], success_end=[b_["success_end"] for b_ in B],
                   pair_L2_first10=[float(np.linalg.norm(C[a_][0][:10, :6] - C[b_][0][:10, :6])) for a_ in range(N_CAND) for b_ in range(a_ + 1, N_CAND)], sec=round(time.time() - t0, 1))
        open(fout, "a").write(json.dumps(rec, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")
        print(f"[o{o}] {r.task} i{init} k{kt} {'트리거' if r.trigger else '비트리거'} 재생 {'일치' if replay_ok else '불일치'} | 점검 {chk} {chk_info} | 결과 {rec['result']} | +10 점수 {np.round([f[0] if f else np.nan for f in rec['fut_score']], 3)} | {rec['sec']}s", flush=True)
        if not chk["restore"] or (args.phase == "smoke" and not all(chk.values())): print(f"STOP: o{o} 점검 실패 -> 즉시 중단", flush=True); break
    if task is not None: task.close()
    tap.close()

if __name__ == "__main__":
    main()
