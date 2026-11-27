"""Counterfactual Interpolation Pilot (CF_INTERP_PLAN.md). 기존 코드·데이터 수정 없음. 출력 results_cf_interp/.
상태: π0.5 후보 24개 전부 실패 + 스크립트 성공 (results_tc_v1/v2/mixcand), 과제당 ≤3, 24개.
기준: A_s = 스크립트(Scripted2) 폐루프 행동(L 스텝, 들어 올리기까지), A_π = 같은 상태 기본 π0.5(시드 규칙, 10스텝 재계획) L 스텝 행동.
보간: 위치·회전 = (1-α)clip(A_π)+α clip(A_s); 그리퍼 = 닫힘 시점 보간 t_c(α)=round((1-α)t_c^π+α t_c^s), 이전 -1 / 이후 +1.
추가 기준 실행: 'pi_orig'(A_π 원본 그대로 재생, α=0 정확 끝점), α=1 은 스크립트와 같은 행동(±1 그리퍼)이라 정확 끝점.
혼합 구간 L 스텝 개루프(10스텝마다 π0.5 forward 만 해서 latent 기록, 행동은 버림) -> 기본 π0.5 폐루프 -> tc_collect 종료·judge2.
Head T: 상태 과제 T 를 학습에 안 쓴 LOTO 헤드 H_{-T} (누수 없음). 기록: 모든 호출 latent·시점, 매 스텝 eef·목표물체 위치·개폐·목표 외 접촉·물체 기울기."""
import argparse, json, time
import numpy as np, pandas as pd, torch
import tc_collect as TC
from tc_collect import HERE, P2, snapshot2, restore2, LiberoTask, StateLogger, TokenTap, make_vla
import tc_scripted as SC
OUT = HERE / "results_cf_full"; OUT.mkdir(exist_ok=True); ALPHAS = [round(0.1 * i, 1) for i in range(11)]

def pick_states(n=24, per_task=3):
    V1 = pd.read_csv(HERE / "results_tc_target/candidates.csv"); v1s = V1.groupby("order").y.max()
    V2 = {json.loads(l)["order"]: json.loads(l) for l in (HERE / "results_tc_v2/full_e25/states.jsonl").read_text().splitlines() if l.strip()}
    MX = {json.loads(l)["order"]: json.loads(l) for l in (HERE / "results_tc_mixcand/full/states.jsonl").read_text().splitlines() if l.strip()}
    ok = []
    for o in sorted(MX):
        pi_any = v1s[o] > 0 or any(x.startswith("정상파지") for x in V2[o]["result"]) or any(c["result"].startswith("정상파지") for c in MX[o]["cands"] if c["name"] != "scripted")
        sc = [c for c in MX[o]["cands"] if c["name"] == "scripted"]
        if not pi_any and sc and sc[0]["result"].startswith("정상파지"): ok.append((o, MX[o]["task"]))
    rng = np.random.default_rng(0); rng.shuffle(ok); cnt = {}; out = []
    for o, t in ok:
        if cnt.get(t, 0) < per_task: out.append(o); cnt[t] = cnt.get(t, 0) + 1
        if len(out) == n: break
    return sorted(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--all", action="store_true"); args = ap.parse_args()
    S = TC.build_pool(); H = TC.build_heads(); idx = pick_states(n=10**6, per_task=10**6) if args.all else pick_states(); idx = idx[:2] if args.smoke else idx
    sub = OUT / ("smoke" if args.smoke else "full"); sub.mkdir(exist_ok=True); fout = sub / "results.jsonl"; json.dump(idx, open(sub / "states.json", "w"))
    done = {(json.loads(l)["order"], json.loads(l)["alpha"]) for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None
    def own(tn, x): h = H[tn]; return float(((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + h["b"])
    def gen(seed):
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        bb = vla.batch_for(ag, wr, task.state8(), task.language); tap.reset()
        env, _ = vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
        return env[0], tap.pop(want_steps=("all",))["suf_all"].float().cpu().numpy().mean(axis=(0, 1)).astype(np.float32)
    def geo(obj, q0):
        pr = task.contact_pairs(); robot = lambda b: ("robot" in b) or ("gripper" in b)
        other = sorted({b if robot(a) else a for a, b in pr if robot(a) != robot(b) and not (b if robot(a) else a).startswith(obj)})
        q = task.quat(obj); tilt = float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q, q0)))))))
        return dict(eef=task.eef().tolist(), obj=task.pos(obj).tolist(), opening=float(task.opening()), touch=bool(task.gripper_touching(obj)), other_contacts=other, tilt=tilt)
    def run_seq(tn, tid, init, t0, seq, obj, q0):
        """seq (L,7) 개루프, 10스텝마다 forward 만 -> 이후 기본 π0.5 폐루프. 반환: 판정·호출·기하."""
        log = StateLogger(task); g, t, ok = [], t0, False; calls, geos = [], []; L = len(seq)
        for i, a in enumerate(seq):
            if i > 0 and i % 10 == 0: _, x = gen(1000 * tid + 17 * init + t); calls.append(dict(t=t, x=x, own=own(tn, x), probe=True))
            task.step(a); g.append(float(a[6])); t += 1; log.record(t); geos.append(geo(obj, q0))
            if task.success(): ok = True; break
        reason = "success" if ok else "max_steps"
        while not ok and t < task.max_steps:
            fa = P2.first_anchor(g)
            if fa is not None and t - (t0 + fa) >= 66: reason = "close+66"; break
            if fa is None and t - t0 >= max(P2.W_CLOSE, L + 10): reason = "no_close"; break
            a, x = gen(1000 * tid + 17 * init + t); calls.append(dict(t=t, x=x, own=own(tn, x), probe=False))
            for j in range(10):
                task.step(a[j]); g.append(float(a[j][6])); t += 1; log.record(t); geos.append(geo(obj, q0))
                if task.success(): ok = True; reason = "success"; break
        p = log.pack(); T = p["obj_touch"]; Hh = T & ~p["obj_support"]; res, tc = P2.judge2(np.array(g), T, Hh)
        if ok and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
        return dict(result=res, grasp=res.startswith("정상파지"), t_close=None if tc is None else int(tc), success_end=ok, reason=reason, calls=calls, geos=geos)
    t_all = time.time()
    for o in idx:
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); tn = r.task; t1 = time.time()
        st = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz")["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        for _ in range(10):
            task.reset(init)
            for k in range(kt):
                for j in range(10): task.step(st[k, j])
            t0 = 10 * kt
            if np.array_equal(gen(1000 * tid + 17 * init + t0)[0], st[kt]): break
        snap = snapshot2(task); sc = SC.Scripted2(task); obj = sc.g["obj"]; q0 = task.quat(obj).copy()
        def script_ref(mk):
            restore2(task, snap); s_ = mk(); A = []
            for _ in range(150):
                a, _ = s_.action(); task.step(a); A.append(a)
                if task.success() or s_.done(): break
            return np.array(A)
        A_s = script_ref(lambda: SC.Scripted2(task)); L = len(A_s)
        # 다른 성공 경로: 높이·속도·잡는 지점이 다른 스크립트 변형 2종 (길이는 L 에 맞춰 자르거나 마지막 행동 반복)
        fitL = lambda A: A[:L] if len(A) >= L else np.concatenate([A, np.repeat(A[-1:], L - len(A), 0)])
        A_v = [fitL(script_ref(lambda: SC.Scripted3(task, hover=0.06, gain=2.0, off=(0.01, 0.0)))), fitL(script_ref(lambda: SC.Scripted3(task, hover=0.14, gain=4.0, off=(0.0, -0.01))))]
        restore2(task, snap); A_p = []; t = t0
        while len(A_p) < L:
            a, _ = gen(1000 * tid + 17 * init + t)
            for j in range(min(10, L - len(A_p))): task.step(a[j]); A_p.append(a[j]); t += 1
        A_p = np.array(A_p, np.float64)
        close_idx = lambda A: int(np.argmax(A[:, 6] > 0)) if (A[:, 6] > 0).any() else len(A)
        tc_s, tc_p = close_idx(A_s), close_idx(A_p); Cs, Cp = np.clip(A_s, -1, 1), np.clip(A_p, -1, 1)
        np.savez_compressed(sub / f"o{o:03d}_ref.npz", A_s=A_s, A_p=A_p, A_v0=A_v[0], A_v1=A_v[1])
        def blend(Cx, tcx, al):
            sq = (1 - al) * Cp + al * Cx; tc = int(round((1 - al) * tc_p + al * tcx)); sq[:, 6] = np.where(np.arange(L) >= tc, 1.0, -1.0); return sq
        rngd = np.random.default_rng(10_000 + o); dirs = rngd.standard_normal((4, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        variants = [("pi_orig", "orig", A_p)] + [(f"{al}", "interp", blend(Cs, tc_s, al)) for al in ALPHAS]
        for vi, Av in enumerate(A_v):
            Cv = np.clip(Av, -1, 1); tcv = close_idx(Av)
            for al in (0.5, 1.0): variants.append((f"v{vi}_{al}", "alt_path", blend(Cv, tcv, al)))
        for di, d in enumerate(dirs):
            for eps in (0.1, 0.25):
                sq = Cp.copy(); sq[:, :3] = np.clip(sq[:, :3] + eps * d, -1, 1); variants.append((f"p{di}_{eps}", "perturb", sq))
        for sh in (-5, 5):
            sq = Cp.copy(); tc = int(np.clip(tc_p + sh, 0, L)); sq[:, 6] = np.where(np.arange(L) >= tc, 1.0, -1.0); variants.append((f"g{sh:+d}", "grip_shift", sq))
        for key, fam, seq in variants:
            if (o, key) in done: continue
            restore2(task, snap); out = run_seq(tn, tid, init, t0, seq, obj, q0)
            lat = np.stack([c["x"] for c in out["calls"]]) if out["calls"] else np.zeros((0, 1024), np.float32)
            np.savez_compressed(sub / f"o{o:03d}_{key}.npz", lat=lat.astype(np.float32), call_t=np.array([c["t"] for c in out["calls"]]), probe=np.array([c["probe"] for c in out["calls"]]), seq=seq.astype(np.float32))
            g0 = out["geos"]; ci = (out["t_close"] if out["t_close"] is not None else None)
            rec = dict(order=o, task=tn, trigger=bool(r.trigger), obj=obj, alpha=key, family=fam, L=L, tc_s=tc_s, tc_p=tc_p, result=out["result"], grasp=out["grasp"], success_end=out["success_end"], t_close=out["t_close"], reason=out["reason"],
                       call_t=[c["t"] for c in out["calls"]], probe=[c["probe"] for c in out["calls"]], own_scores=[c["own"] for c in out["calls"]],
                       close_rel=(np.array(g0[ci - 1]["eef"]) - np.array(g0[ci - 1]["obj"])).tolist() if ci and ci <= len(g0) else None,
                       min_dist=float(min(np.linalg.norm(np.array(x["eef"]) - np.array(x["obj"])) for x in g0[:L])) if g0 else None,
                       n_other_contact_steps=int(sum(bool(x["other_contacts"]) for x in g0[:L])), max_tilt=float(max(x["tilt"] for x in g0[:L])) if g0 else None)
            open(fout, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
        R = [json.loads(l) for l in fout.read_text().splitlines() if json.loads(l)["order"] == o]
        print(f"[o{o}] {tn} L={L} t_c π={tc_p} s={tc_s} | " + " ".join(f"{x['alpha']}:{'S' if x['grasp'] else '.'}" for x in R) + f" | {time.time() - t1:.0f}s", flush=True)
    if task is not None: task.close()
    tap.close(); print(f"총 {time.time() - t_all:.0f}s")

if __name__ == "__main__":
    main()
