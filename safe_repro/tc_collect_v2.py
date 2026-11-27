"""데이터 v2: 후보 행동을 잡는 순간까지 실행 (후보 청크 앞 EXEC=25 스텝), 이후 기존 정책 (시드 1000*tid+17*init+t, 10스텝마다 호출).
v1(10스텝)에서 첫 닫힘의 99%가 기존 정책 구간에서 일어나 후보가 파지 결과를 거의 결정하지 못했다 -> 후보 영향 구간을 늘린다.
상태: 기존 유효 247개, 후보: 기존 8개 청크 그대로(재생성 후 기존 npz 와 정확 일치 확인). R=1. 기존 코드·데이터 수정 없음. 출력 results_tc_v2/.
저장: 후보별 첫 파지 결과, 첫 닫힘, 종료 사유, 모든 정책 호출 시점·suf_mean latent·eef. 종료 규칙·판정은 tc_collect 와 같음(첫 닫힘 후 66스텝 / 닫힘 없이 120스텝 / 성공)."""
import argparse, json, time
import numpy as np, pandas as pd, torch
import tc_collect as TC
from tc_collect import HERE, P2, snapshot2, restore2, LiberoTask, StateLogger, TokenTap, make_vla, N_CAND, OFF
OUT = HERE / "results_tc_v2"; OUT.mkdir(exist_ok=True); MAX_TRY = 10

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--exec", type=int, default=25); args = ap.parse_args(); EX = args.exec
    S = TC.build_pool(); H = TC.build_heads(); ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
    r4 = [json.loads(l)["order"] for l in (HERE / "results_tc_r4/full/states.jsonl").read_text().splitlines() if l.strip()]
    idx = sorted(v20 | set(r4)); idx = idx[:3] if args.smoke else idx
    sub = OUT / (f"smoke_e{EX}" if args.smoke else f"full_e{EX}"); sub.mkdir(exist_ok=True); fout = sub / "states.jsonl"
    done = {json.loads(l)["order"] for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None
    def own(tname, x): h = H[tname]; return float(((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + h["b"])
    def gen(seed):
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        bb = vla.batch_for(ag, wr, task.state8(), task.language); tap.reset()
        env, _ = vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
        return env[0], tap.pop(want_steps=("all",))["suf_all"].float().cpu().numpy().mean(axis=(0, 1)).astype(np.float32)
    def rollout(tname, first, tid, init, t0):
        log = StateLogger(task); g, t, ok = [], t0, False; calls = []; reason = "max_steps"; plan = list(first[:EX]); 
        while t < task.max_steps:
            n = len(plan) if t == t0 else 10
            for j in range(n):
                task.step(plan[j]); g.append(float(plan[j][6])); t += 1; log.record(t)
                if task.success(): ok = True; break
            if ok: reason = "success"; break
            fa = P2.first_anchor(g)
            if fa is not None and t - (t0 + fa) >= 66: reason = "close+66"; break
            if fa is None and t - t0 >= P2.W_CLOSE: reason = "no_close_120"; break
            a, x = gen(1000 * tid + 17 * init + t); plan = list(a[:10]); calls.append(dict(t=t, x=x, eef=task.eef().copy(), own=own(tname, x)))
        p = log.pack(); T = p["obj_touch"]; Hh = T & ~p["obj_support"]; res, tc = P2.judge2(np.array(g), T, Hh)
        if ok and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
        return dict(result=res, t_close=None if tc is None else t0 + tc, calls=calls, reason=reason, t_end=t, success_end=ok)
    t_all = time.time()
    for o in idx:
        if o in done: continue
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); t0_ = time.time()
        old = np.load(HERE / ("results_tc_r3/full" if o in v20 else "results_tc_r4/full") / f"o{o:03d}.npz"); st = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz")["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        tries = 0
        while tries < MAX_TRY:
            tries += 1; task.reset(init)
            for k in range(kt):
                for j in range(10): task.step(st[k, j])
            t = 10 * kt; c0 = gen(1000 * tid + 17 * init + t)
            if np.array_equal(c0[0], st[kt]): break
        C = [c0] + [gen(1000 * tid + 17 * init + t + OFF * s) for s in range(1, N_CAND)]
        match = all(np.array_equal(C[s][0].astype(np.float32), old["cand_chunk"][s]) for s in range(N_CAND))
        snap = snapshot2(task); B = []
        for s in range(N_CAND): restore2(task, snap); B.append(rollout(r.task, C[s][0], tid, init, t))
        np.savez_compressed(sub / f"o{o:03d}.npz", **{f"c{s}_lat": (np.stack([c["x"] for c in b["calls"]]) if b["calls"] else np.zeros((0, 1024))).astype(np.float32) for s, b in enumerate(B)},
                            **{f"c{s}_t": np.array([c["t"] for c in b["calls"]], np.int32) for s, b in enumerate(B)}, **{f"c{s}_eef": np.array([c["eef"] for c in b["calls"]]) for s, b in enumerate(B)})
        rec = dict(order=o, task=r.task, init=init, k=kt, t0=t, exec=EX, trigger=bool(r.trigger), tries=tries, cand_match_stored=match,
                   result=[b["result"] for b in B], t_close=[b["t_close"] for b in B], reason=[b["reason"] for b in B], t_end=[b["t_end"] for b in B], success_end=[b["success_end"] for b in B],
                   call_t=[[c["t"] for c in b["calls"]] for b in B], own_scores=[[c["own"] for c in b["calls"]] for b in B], sec=round(time.time() - t0_, 1))
        open(fout, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
        y = [x.startswith("정상파지") for x in rec["result"]]
        print(f"[o{o}] 시도 {tries} 후보일치 {match} | 첫 파지 성공 {sum(y)}/8 {'혼합' if 0 < sum(y) < 8 else ''} | {rec['sec']}s", flush=True)
    if task is not None: task.close()
    tap.close(); print(f"총 {time.time() - t_all:.0f}s")

if __name__ == "__main__":
    main()
