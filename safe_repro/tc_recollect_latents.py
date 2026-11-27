"""전체 롤아웃 호출 latent 재수집 (R=1). 기존 247 상태·후보 1,976 그대로. 기존 코드·데이터 수정 없음. 출력 results_tc_alllat/.
절차(상태마다): r4 와 같은 저장 행동 개루프 재생 -> 후보0 첫 청크 정확 일치까지 최대 10회 -> 후보 8개 생성(기존 npz 청크·latent 와 비교)
  -> snapshot2 -> 후보마다 restore2 후 tc_collect.rollout 과 같은 실행·종료·판정, 모든 정책 호출의 suf_mean latent·eef·호출 시점 저장.
롤아웃 평균 Failure Score 정의(학습 시 계산): 분기 후 정책 호출(t0+10, t0+20, ... 종료 전 마지막 호출)마다 fold 헤드 H_{-T}(suf_mean) 의 평균.
  후보 자신의 생성 호출(t0, 현재 시점 점수)은 제외. 종료 사유: success(과제 성공), close+66(첫 닫힘 후 66스텝), no_close_120(닫힘 없이 120스텝), max_steps.
검증(기록만, 제외 안 함): 후보 청크·latent 일치, 호출 시점열·첫 파지 라벨·첫 닫힘이 기존 반복 3회 중 하나와 같은지,
  자기 과제 헤드 점수(검증용만)가 기존 반복 점수와 같은지(최대차), 렌더 잡음으로 기존 반복끼리도 갈렸던 후보인지.
"""
import argparse, json, time
import numpy as np, pandas as pd, torch
import tc_collect as TC
from tc_collect import HERE, P2, snapshot2, restore2, LiberoTask, StateLogger, TokenTap, make_vla, N_CAND, OFF
OUT = HERE / "results_tc_alllat"; OUT.mkdir(exist_ok=True); MAX_TRY = 10

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args()
    S = TC.build_pool(); H = TC.build_heads(); ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
    REC = {}
    for f, keep in (("results_tc_r3/full/states.jsonl", True), ("results_tc_r4/full/states.jsonl", False)):
        for l in (HERE / f).read_text().splitlines():
            r = json.loads(l)
            if not keep or r["order"] in v20: REC[r["order"]] = r
    idx = sorted(REC)[:3] if args.smoke else sorted(REC)
    sub = OUT / ("smoke" if args.smoke else "full"); sub.mkdir(exist_ok=True); fout = sub / "states.jsonl"
    done = {json.loads(l)["order"] for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None
    def own(tname, x): h = H[tname]; return float(((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + h["b"])
    def gen(seed):
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        bb = vla.batch_for(ag, wr, task.state8(), task.language); tap.reset()
        env, _ = vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
        return env[0], tap.pop(want_steps=("all",))["suf_all"].float().cpu().numpy().mean(axis=(0, 1)).astype(np.float32)
    def rollout(tname, first, tid, init, t0):
        log = StateLogger(task); g, t, a, ok = [], t0, first, False; calls = []; reason = "max_steps"
        while t < task.max_steps:
            for j in range(10):
                task.step(a[j]); g.append(float(a[j][6])); t += 1; log.record(t)
                if task.success(): ok = True; break
            if ok: reason = "success"; break
            fa = P2.first_anchor(g)
            if fa is not None and t - (t0 + fa) >= 66: reason = "close+66"; break
            if fa is None and t - t0 >= P2.W_CLOSE: reason = "no_close_120"; break
            a, x = gen(1000 * tid + 17 * init + t); calls.append(dict(t=t, x=x, eef=task.eef().copy(), own=own(tname, x)))
        p = log.pack(); T = p["obj_touch"]; Hh = T & ~p["obj_support"]; res, tc = P2.judge2(np.array(g), T, Hh)
        if ok and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
        return dict(result=res, t_close=None if tc is None else t0 + tc, calls=calls, reason=reason, t_end=t, success_end=ok)
    t_all = time.time()
    for o in idx:
        if o in done: continue
        r = S.iloc[o]; rec = REC[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); t0_ = time.time()
        old = np.load(HERE / ("results_tc_r3/full" if o in v20 else "results_tc_r4/full") / f"o{o:03d}.npz")
        z = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); st = z["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        tries, devs = 0, []
        while tries < MAX_TRY:
            tries += 1; task.reset(init)
            for k in range(kt):
                for j in range(10): task.step(st[k, j])
            t = 10 * kt; c0 = gen(1000 * tid + 17 * init + t); devs.append(float(np.abs(c0[0] - st[kt]).max()))
            if devs[-1] == 0.0: break
        C = [c0] + [gen(1000 * tid + 17 * init + t + OFF * s) for s in range(1, N_CAND)]
        chunk_dev = [float(np.abs(C[s][0].astype(np.float32) - old["cand_chunk"][s]).max()) for s in range(N_CAND)]
        lat_dev = [float(np.abs(C[s][1] - old["cand_latent"][s]).max()) for s in range(N_CAND)]
        snap = snapshot2(task); B = []
        for s in range(N_CAND): restore2(task, snap); B.append(rollout(r.task, C[s][0], tid, init, t))
        cand = []
        for s, b in enumerate(B):
            ts = [c["t"] for c in b["calls"]]; sc = [c["own"] for c in b["calls"]]
            old_ts = [[c[0] for c in rec["fut_score_all"][s][q]] for q in range(rec["R"])]; old_sc = [[c[1] for c in rec["fut_score_all"][s][q]] for q in range(rec["R"])]
            same_ts = [ts == ot for ot in old_ts]; dmax = [float(np.max(np.abs(np.array(sc) - np.array(os_)))) if len(sc) == len(os_) and sc else (0.0 if not sc and not os_ else np.inf) for os_ in old_sc]
            lab = "정상파지" if b["result"].startswith("정상파지") else b["result"]; old_lab = ["정상파지" if x.startswith("정상파지") else x for x in rec["result"][s]]
            cand.append(dict(cand=s, n_calls=len(ts), call_t=ts, reason=b["reason"], t_end=b["t_end"], t_close=b["t_close"], success_end=b["success_end"], result=b["result"],
                             label_match_majority=lab == max(set(old_lab), key=old_lab.count), label_match_any=lab in old_lab, call_times_match_any=any(same_ts),
                             score_maxdiff_best=min(dmax), score_exact_any=min(dmax) == 0.0, tclose_match_any=b["t_close"] in rec["t_close"][s],
                             old_reps_diverged=not all(rec["rep_same_actions"][s]) if "rep_same_actions" in rec else None, own_mean=float(np.mean(sc)) if sc else None))
        np.savez_compressed(sub / f"o{o:03d}.npz", **{f"c{s}_lat": np.stack([c["x"] for c in b["calls"]]).astype(np.float32) if b["calls"] else np.zeros((0, 1024), np.float32) for s, b in enumerate(B)},
                            **{f"c{s}_t": np.array([c["t"] for c in b["calls"]], np.int32) for s, b in enumerate(B)}, **{f"c{s}_eef": np.array([c["eef"] for c in b["calls"]]) for s, b in enumerate(B)})
        out = dict(order=o, task=r.task, init=init, k=kt, t0=t, tries=tries, cand0_dev_per_try=devs, cand_chunk_dev=chunk_dev, cand_latent_dev=lat_dev, cands=cand, sec=round(time.time() - t0_, 1))
        open(fout, "a").write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"[o{o}] 시도 {tries} | 후보 일치 {max(chunk_dev + lat_dev) == 0} | 라벨 일치 {sum(c['label_match_majority'] for c in cand)}/8 | 호출열 일치 {sum(c['call_times_match_any'] for c in cand)}/8 | 점수 정확 일치 {sum(c['score_exact_any'] for c in cand)}/8 | {out['sec']}s", flush=True)
    if task is not None: task.close()
    tap.close(); print(f"총 {time.time() - t_all:.0f}s")

if __name__ == "__main__":
    main()
