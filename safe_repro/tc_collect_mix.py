"""혼합 후보 수집 (사용자 지시 2026-11-23: 1번 π0.5 추가 샘플 + 2번 스크립트 파지 후보 섞기). 기존 v2(π0.5 후보 8개, 25스텝 실행)에 더해:
  (A) v2 에서 성공 후보가 없던 상태: 노이즈 1.5배 π0.5 후보 8개 추가 (시드 base+t+OFF*(8+s), 노이즈 = 1.5*randn), 25스텝 실행
  (B) 모든 상태: 스크립트 파지 후보 1개 (tc_scripted.Scripted2: 시뮬레이터 물체 정보 사용 -> 학습 데이터의 성공 사례 확보용, 실제 복구에는 미사용)
  이후는 기존 정책(시드 규칙, 10스텝마다), tc_collect 와 같은 종료·judge2. 모든 정책 호출의 suf_mean latent·시점·eef 저장. 출력 results_tc_mixcand/full/."""
import json, time, argparse
import numpy as np, pandas as pd, torch
import tc_collect as TC
from tc_collect import HERE, P2, snapshot2, restore2, LiberoTask, StateLogger, TokenTap, make_vla, OFF
import tc_scripted as SC
OUT = HERE / "results_tc_mixcand"; OUT.mkdir(exist_ok=True); EX = 25; TEMP = 1.5

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args()
    S = TC.build_pool(); H = TC.build_heads(); V2 = {json.loads(l)["order"]: json.loads(l) for l in (HERE / "results_tc_v2/full_e25/states.jsonl").read_text().splitlines() if l.strip()}
    idx = sorted(V2)[:3] if args.smoke else sorted(V2); sub = OUT / ("smoke" if args.smoke else "full"); sub.mkdir(exist_ok=True); fout = sub / "states.jsonl"
    done = {json.loads(l)["order"] for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None
    def own(tn, x): h = H[tn]; return float(((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + h["b"])
    def gen(seed, temp=1.0):
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        bb = vla.batch_for(ag, wr, task.state8(), task.language); tap.reset()
        env, _ = vla.denoise(bb, temp * torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
        return env[0], tap.pop(want_steps=("all",))["suf_all"].float().cpu().numpy().mean(axis=(0, 1)).astype(np.float32)
    def rollout(tn, tid, init, t0, first=None, scripted=False):
        log = StateLogger(task); g, t, ok = [], t0, False; calls = []; reason = "max_steps"; acts = []
        if scripted:
            sc = SC.Scripted2(task)
            for _ in range(150):
                a, _ = sc.action(); task.step(a); acts.append(a); g.append(float(a[6])); t += 1; log.record(t)
                if task.success(): ok = True; break
                if sc.done(): break
            plan = []
        else: plan = list(first[:EX])
        while not ok and t < task.max_steps:
            for j in range(len(plan)):
                task.step(plan[j]); acts.append(plan[j]); g.append(float(plan[j][6])); t += 1; log.record(t)
                if task.success(): ok = True; break
            if ok: break
            fa = P2.first_anchor(g)
            if fa is not None and t - (t0 + fa) >= 66: reason = "close+66"; break
            if fa is None and t - t0 >= P2.W_CLOSE: reason = "no_close_120"; break
            a, x = gen(1000 * tid + 17 * init + t); plan = list(a[:10]); calls.append(dict(t=t, x=x, eef=task.eef().copy(), own=own(tn, x)))
        if ok: reason = "success"
        p = log.pack(); T = p["obj_touch"]; Hh = T & ~p["obj_support"]; res, tc = P2.judge2(np.array(g), T, Hh)
        if ok and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
        return dict(result=res, t_close=None if tc is None else t0 + tc, calls=calls, reason=reason, t_end=t, success_end=ok, acts=np.array(acts[:50], np.float32))
    t_all = time.time()
    for o in idx:
        if o in done: continue
        r = S.iloc[o]; v = V2[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); t0_ = time.time()
        st = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz")["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        for _ in range(10):
            task.reset(init)
            for k in range(kt):
                for j in range(10): task.step(st[k, j])
            t = 10 * kt; c0 = gen(1000 * tid + 17 * init + t)
            if np.array_equal(c0[0], st[kt]): break
        need = not any(x.startswith("정상파지") for x in v["result"])
        C = [(f"pi_t{TEMP}_{s}", gen(1000 * tid + 17 * init + t + OFF * (8 + s), TEMP)) for s in range(8)] if need else []
        snap = snapshot2(task); B = []
        for name, (ch, lat) in C: restore2(task, snap); B.append((name, ch, lat, rollout(r.task, tid, init, t, first=ch)))
        restore2(task, snap)
        if SC.Scripted2(task).ok: restore2(task, snap); B.append(("scripted", None, None, rollout(r.task, tid, init, t, scripted=True)))  # 집기 대상이 없는 과제(서랍·손잡이 등)는 스크립트 후보 없음
        np.savez_compressed(sub / f"o{o:03d}.npz", **{f"{n}_lat": (np.stack([c["x"] for c in b["calls"]]) if b["calls"] else np.zeros((0, 1024))).astype(np.float32) for n, _, _, b in B},
                            **{f"{n}_t": np.array([c["t"] for c in b["calls"]], np.int32) for n, _, _, b in B}, **{f"{n}_acts": b["acts"] for n, _, _, b in B},
                            **{f"{n}_chunk": ch for n, ch, _, _ in B if ch is not None}, **{f"{n}_candlat": lat for n, _, lat, _ in B if lat is not None})
        rec = dict(order=o, task=r.task, init=init, k=kt, t0=t, trigger=bool(r.trigger), v2_has_success=not need, cands=[dict(name=n, result=b["result"], t_close=b["t_close"], reason=b["reason"], t_end=b["t_end"],
                   success_end=b["success_end"], call_t=[c["t"] for c in b["calls"]], own_scores=[c["own"] for c in b["calls"]]) for n, _, _, b in B], sec=round(time.time() - t0_, 1))
        open(fout, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
        res = {c["name"]: c["result"] for c in rec["cands"]}; npi = sum(x.startswith("정상파지") for k_, x in res.items() if k_ != "scripted")
        print(f"[o{o}] v2 성공후보 {'있음' if not need else '없음'} | 추가 π0.5(1.5x) 성공 {npi}/{len(C)} | 스크립트 {res.get('scripted', '없음(집기 과제 아님)')} | {rec['sec']}s", flush=True)
    if task is not None: task.close()
    tap.close(); print(f"총 {time.time() - t_all:.0f}s")

if __name__ == "__main__":
    main()
