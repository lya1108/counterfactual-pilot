"""Test-time Reward Guidance 파일럿 (교수님 설계): 현재 VLA latent(Prefix)+후보 trajectory -> 미래 Failure Score 회귀 Predictor
(tc_train_v2reg, LOTO fold 모델: 평가 과제를 학습에 안 쓴 모델)의 -예측 점수를 reward 로
π0.5 flow matching denoise 를 유도 (Pi05Steer.denoise 의 terms: 매 denoise step 에 clean 추정의 앞 EXEC 스텝 행동에 대한 reward 기울기를
단위 정규화해 λ/K 만큼 더함). 분기 상태(v2 상태)에서 첫 닫힘 전까지 매 정책 호출마다 적용, 이후 기본 정책.
조건: base(유도 없음, 시드 규칙) | bon8(매 호출 8개 샘플 중 분류기 최고) | guide λ. 결과: 첫 파지 성공, 창 안 과제 성공. 출력 results_tc_guidance/."""
import argparse, json, time
import numpy as np, pandas as pd, torch
import tc_collect as TC
from tc_collect import HERE, P2, LiberoTask, StateLogger, TokenTap, make_vla
import tc_train_v2reg as RG
OUT = HERE / "results_tc_guidance"; OUT.mkdir(exist_ok=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--orders", default=""); ap.add_argument("--conds", default="base,bon8,g1,g3,g10"); ap.add_argument("--exec", type=int, default=25)
    ap.add_argument("--tag", default="pilot"); ap.add_argument("--target", default="first"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--trigger_only", action="store_true"); args = ap.parse_args(); EX = args.exec
    S = TC.build_pool(); V2 = {json.loads(l)["order"]: json.loads(l) for l in (HERE / f"results_tc_v2/full_e{EX}/states.jsonl").read_text().splitlines() if l.strip()}
    idx = [int(o) for o in args.orders.split(",")] if args.orders else sorted(o for o in V2 if (V2[o]["trigger"] or not args.trigger_only))
    if args.limit: idx = idx[:args.limit]
    sub = OUT / f"{args.tag}_e{EX}"; sub.mkdir(exist_ok=True); fout = sub / "results.jsonl"
    done = {(json.loads(l)["order"], json.loads(l)["cond"]) for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None; models = {}
    def model(tname):
        if tname not in models:
            ck = torch.load(HERE / f"results_tc_v2reg/e{EX}/model_{args.target}_P6+T_{tname.replace('/', '_')}.pt"); net = RG.Net(ck["d"]).cuda(); net.load_state_dict(ck["state"]); net.eval()
            models[tname] = (net, {k: v.float().cuda() for k, v in ck["prm"].items()}, ck["ym"], ck["ys"])
        return models[tname]
    def prefix_agg():
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        bb = vla.batch_for(ag, wr, task.state8(), task.language); return bb
    def scorer(tname, p6):
        net, m, ym, ys = model(tname); zp = ((torch.tensor(p6, device="cuda") - m["pm"]) / m["ps"]) @ m["V"].T
        def f(a_env, ctx=None):  # a_env (N, t_r, 7) 환경 단위 -> reward = -(예측 미래 Failure Score)
            x = torch.cat([zp.expand(a_env.shape[0], -1), a_env[:, :EX].reshape(a_env.shape[0], -1)], 1)
            return -(net((x - m["xm"]) / m["xs"]) * ys + ym)
        return f
    def call(tname, seed, cond):
        bb = prefix_agg(); tap.reset()
        env0, _ = vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
        g = tap.pop(want_steps=("all",)); pi, pl = g["pre_img"].float().cpu().numpy(), g["pre_lang"].float().cpu().numpy()
        p6 = np.concatenate([pi[:64].mean(0), pi[64:].mean(0), pl.mean(0)]).astype(np.float32); f = scorer(tname, p6)
        if cond == "base": return env0[0]
        if cond == "bon8":
            envs = [env0[0]] + [vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed + 1_000_003 * s)), [], None) [0] for s in range(1, 8)]
            with torch.no_grad(): sc = f(torch.tensor(np.stack(envs), dtype=torch.float32, device="cuda")).cpu().numpy()
            return envs[int(sc.argmax())]
        lam = float(cond[1:]); env = vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [(f, lam)], None, t_r=EX); return env[0]
    t_all = time.time()
    for o in idx:
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k)
        st = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz")["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        for cond in args.conds.split(","):
            if (o, cond) in done: continue
            t1 = time.time(); task.reset(init)
            for k in range(kt):
                for j in range(10): task.step(st[k, j])
            t0 = 10 * kt; t = t0; log = StateLogger(task); gl = []; ok = False; closed = False; n_guided = 0
            while t < task.max_steps:
                seed = 1000 * tid + 17 * init + t; a = call(r.task, seed, cond if not closed else "base"); n_guided += int(not closed and cond != "base")
                n = EX if t == t0 else 10
                for j in range(n):
                    task.step(a[j]); gl.append(float(a[j][6])); t += 1; log.record(t)
                    if task.success(): ok = True; break
                if ok: break
                fa = P2.first_anchor(gl); closed = fa is not None
                if fa is not None and t - (t0 + fa) >= 66: break
                if fa is None and t - t0 >= P2.W_CLOSE: break
            p = log.pack(); Tt = p["obj_touch"]; Hh = Tt & ~p["obj_support"]; res, tc = P2.judge2(np.array(gl), Tt, Hh)
            if ok and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
            rec = dict(order=o, task=r.task, trigger=bool(r.trigger), cond=cond, result=res, grasp=res.startswith("정상파지"), success_end=ok, t_close=None if tc is None else t0 + tc, n_guided_calls=n_guided, sec=round(time.time() - t1, 1))
            open(fout, "a").write(json.dumps(rec, ensure_ascii=False) + "\n"); print(f"[o{o}] {cond}: {res} ({rec['sec']}s)", flush=True)
    if task is not None: task.close()
    tap.close(); print(f"총 {time.time() - t_all:.0f}s")

if __name__ == "__main__":
    main()
