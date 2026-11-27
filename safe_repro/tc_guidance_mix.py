"""질문: 미래 Failure Score 예측 Network 의 gradient 가 π0.5 가 원래 못 만들던 성공 행동을 만들어 내는가.
대상: π0.5 후보 24개(v1 8·v2 8·1.5x 노이즈 8)가 전부 실패했고 스크립트 파지는 성공한 상태 30개(results_tc_mixcand/guidance_states.json).
Network: tc_train_mix 'first|with_scripted' LOTO fold 모델(해당 상태 과제를 학습에 안 쓴 모델). reward = -예측 미래 Failure Score.
유도: Pi05Steer.denoise terms — 매 denoise step 에 clean 추정(앞 50스텝, 환경 단위)에 대한 reward 기울기를 단위 정규화해 λ/K 만큼 더함.
매 정책 호출(10스텝마다)에 적용, 첫 닫힘 이후는 기본 정책. 조건: base | g2 | g8 | g32 | rand8(무작위 고정 방향 기울기, λ=8 대조).
기록: 첫 파지 결과(judge2), 과제 성공, 호출별 기본 행동 대비 유도 행동 변화(앞 10스텝 위치 L2), 예측 점수(기본 vs 유도). 출력 results_tc_guidance_mix/."""
import argparse, json, time
import numpy as np, torch
import tc_collect as TC
from tc_collect import HERE, P2, LiberoTask, StateLogger, TokenTap, make_vla
import tc_train_v2reg as RG
import tc_train_spatial as SPN
OUT = HERE / "results_tc_guidance_mix"; OUT.mkdir(exist_ok=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--conds", default="base,g2,g8,g32,rand8"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tag", default="pilot"); ap.add_argument("--model", choices=["mix", "spatial", "cf"], default="mix"); ap.add_argument("--cfname", default="mean_all_mse"); ap.add_argument("--states", default="results_tc_mixcand/guidance_states.json"); args = ap.parse_args()
    S = TC.build_pool(); idx = json.load(open(HERE / args.states)); idx = idx[:args.limit] if args.limit else idx
    sub = OUT / args.tag; sub.mkdir(exist_ok=True); fout = sub / "results.jsonl"
    done = {(json.loads(l)["order"], json.loads(l)["cond"]) for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None; models = {}
    def model(tn):
        if tn not in models:
            ck = torch.load(HERE / (f"results_cf_train/model_{args.cfname}_{tn.replace('/', '_')}.pt" if args.model == "cf" else f"results_tc_mixtrain/model_first_with_scripted_{tn.replace('/', '_')}.pt")); net = RG.Net(ck["d"]).cuda(); net.load_state_dict(ck["state"]); net.eval()
            models[tn] = (net, {k: v.float().cuda() for k, v in ck["prm"].items()}, ck["ym"], ck["ys"])
        return models[tn]
    def predictor(tn, p6):
        net, m, ym, ys = model(tn); zp = ((torch.tensor(p6, device="cuda") - m["pm"]) / m["ps"]) @ m["V"].T
        def score(a_env):  # (N,50,7) -> 예측 미래 Failure Score
            x = torch.cat([zp.expand(a_env.shape[0], -1), a_env[:, :50].reshape(a_env.shape[0], -1)], 1); return net((x - m["xm"]) / m["xs"]) * ys + ym
        return score
    def predictor_spatial(tn, pi, pl):
        if ("sp", tn) not in models:
            ck = torch.load(HERE / f"results_tc_spatial/model_{tn.replace('/', '_')}.pt"); net = SPN.SpatialNet(dt=ck["dt"]).cuda(); net.load_state_dict(ck["state"]); net.eval()
            models[("sp", tn)] = (net, {k: v.numpy() for k, v in ck["pca"].items()}, {k: torch.tensor(np.asarray(v), dtype=torch.float32, device="cuda") for k, v in ck["nrm"].items()})
        net, pca, nrm = models[("sp", tn)]; zi, zl = SPN.apply_pca(pi[None], pl.mean(0)[None], pca)
        I_ = (torch.tensor(zi, device="cuda") - nrm["im_m"]) / nrm["im_s"]; L_ = (torch.tensor(zl, device="cuda") - nrm["la_m"]) / nrm["la_s"]
        def score(a_env):
            n = a_env.shape[0]; T_ = (a_env[:, :50].reshape(n, -1) - nrm["tm"]) / nrm["ts"]
            return net(I_.expand(n, -1, -1, -1, -1), L_.expand(n, -1), T_) * nrm["ys"] + nrm["ym"]
        return score
    def call(tn, seed, cond, rng_w):
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(); bb = vla.batch_for(ag, wr, task.state8(), task.language)
        noise = torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)); tap.reset()
        base = vla.denoise(bb, noise, [], None); g = tap.pop(want_steps=("all",)); pi, pl = g["pre_img"].float().cpu().numpy(), g["pre_lang"].float().cpu().numpy()
        p6 = np.concatenate([pi[:64].mean(0), pi[64:].mean(0), pl.mean(0)]).astype(np.float32); sc = predictor_spatial(tn, pi, pl) if args.model == 'spatial' else predictor(tn, p6)
        if cond == "base": a = base
        elif cond.startswith("rand"):
            w = rng_w; a = vla.denoise(bb, noise, [(lambda x, c: (x[:, :50].reshape(x.shape[0], -1) * w).sum(1), float(cond[4:]))], None, t_r=50); tap.reset()
        else: a = vla.denoise(bb, noise, [(lambda x, c: -sc(x), float(cond[1:]))], None, t_r=50); tap.reset()
        with torch.no_grad(): s0, s1 = (float(sc(torch.tensor(v, dtype=torch.float32, device="cuda"))[0]) for v in (base, a))
        return a[0], dict(score_base=s0, score_used=s1, dpos10=float(np.linalg.norm(a[0][:10, :3].sum(0) - base[0][:10, :3].sum(0))), dmax=float(np.abs(a[0] - base[0]).max()))
    t_all = time.time()
    for o in idx:
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); st = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz")["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        for cond in args.conds.split(","):
            if (o, cond) in done: continue
            t1 = time.time(); task.reset(init)
            for k in range(kt):
                for j in range(10): task.step(st[k, j])
            t0 = 10 * kt; t = t0; log = StateLogger(task); gl = []; ok = False; closed = False; info = []
            rng_w = torch.tensor(np.random.default_rng(o).standard_normal(350), dtype=torch.float32, device="cuda")
            while t < task.max_steps:
                a, inf = call(r.task, 1000 * tid + 17 * init + t, cond if not closed else "base", rng_w); info.append(dict(t=t, guided=not closed and cond != "base", **inf))
                for j in range(10):
                    task.step(a[j]); gl.append(float(a[j][6])); t += 1; log.record(t)
                    if task.success(): ok = True; break
                if ok: break
                fa = P2.first_anchor(gl); closed = fa is not None
                if fa is not None and t - (t0 + fa) >= 66: break
                if fa is None and t - t0 >= P2.W_CLOSE: break
            p = log.pack(); Tt = p["obj_touch"]; Hh = Tt & ~p["obj_support"]; res, tc = P2.judge2(np.array(gl), Tt, Hh)
            if ok and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
            gi = [x for x in info if x["guided"]]
            rec = dict(order=o, task=r.task, trigger=bool(r.trigger), cond=cond, result=res, grasp=res.startswith("정상파지"), success_end=ok, t_close=None if tc is None else t0 + tc,
                       n_guided=len(gi), mean_dpos10=float(np.mean([x["dpos10"] for x in gi])) if gi else 0.0, mean_score_drop=float(np.mean([x["score_base"] - x["score_used"] for x in gi])) if gi else 0.0, calls=info, sec=round(time.time() - t1, 1))
            open(fout, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[o{o}] {cond:6s} -> {res} | 유도 호출 {rec['n_guided']} | 행동 변화(앞10 위치) {rec['mean_dpos10']:.3f} | 예측점수 감소 {rec['mean_score_drop']:+.3f} | {rec['sec']}s", flush=True)
    if task is not None: task.close()
    tap.close(); print(f"총 {time.time() - t_all:.0f}s")

if __name__ == "__main__":
    main()
