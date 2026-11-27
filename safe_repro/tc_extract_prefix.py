"""유효 247 상태의 행동 생성 이전 Prefix Latent 추출·검증. 기존 코드·데이터 수정 없음. 출력 results_tc_prefix/.
상태마다: 저장 행동 개루프 재생 -> 후보0(시드 base+t) 첫 청크가 저장 행동과 정확히 같을 때까지 최대 10회 재시도
  (시도별 손목·정면 영상 해시, eef 차, 후보0 차 기록) -> 사용 관측에서 후보 8개 시드 전부 실행:
  (a) prefix(pre_img 128x2048 = 정면 64 + 손목 64 토큰[8x8 풀링], pre_lang n x 2048) 가 8개 시드에서 비트 단위로 같은지
  (b) 후보 청크·후보 latent(suf_mean) 가 기존 수집 npz 와 같은지(최대차)
  불일치여도 제외하지 않고 원인 정보와 함께 저장(match 플래그).
저장: o###.npz -- pre_img, pre_lang (float32 원본 토큰), agg6144 = [정면평균, 손목평균, 언어평균], agg2048 = 유효 토큰 전체 평균.
"""
import argparse, hashlib, json, time
import numpy as np, pandas as pd, torch
import tc_collect as TC
from tc_collect import HERE, LiberoTask, TokenTap, make_vla, N_CAND, OFF, TOL
OUT = HERE / "results_tc_prefix"; OUT.mkdir(exist_ok=True); MAX_TRY = 10
md5 = lambda x: hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()[:10]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args()
    S = TC.build_pool(); ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
    r4 = [json.loads(l)["order"] for l in (HERE / "results_tc_r4/full/states.jsonl").read_text().splitlines() if l.strip()]
    idx = sorted(v20) + r4; idx = idx[:3] if args.smoke else idx
    sub = OUT / ("smoke" if args.smoke else "full"); sub.mkdir(exist_ok=True); fout = sub / "states.jsonl"
    done = {json.loads(l)["order"] for l in fout.read_text().splitlines()} if fout.exists() else set()
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None

    def gen(seed):
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        bb = vla.batch_for(ag, wr, task.state8(), task.language); tap.reset()
        env, _ = vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
        g = tap.pop(want_steps=("all",))
        return env[0], g["suf_all"].float().cpu().numpy().mean(axis=(0, 1)).astype(np.float32), g["pre_img"].float().cpu().numpy(), g["pre_lang"].float().cpu().numpy()

    t_all = time.time()
    for o in idx:
        if o in done: continue
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); t0 = time.time()
        src = "results_tc_r3/full" if o in v20 else "results_tc_r4/full"; old = np.load(HERE / src / f"o{o:03d}.npz")
        z = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); st_act, st_eef = z["actions"], z["eef"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        tries, log = 0, []
        while tries < MAX_TRY:
            tries += 1; task.reset(init); eef = []
            for k in range(kt):
                for j in range(10): task.step(st_act[k, j]); eef.append(task.eef().copy())
            t = 10 * kt; c0 = gen(1000 * tid + 17 * init + t)
            log.append(dict(try_=tries, eef_dev=float(np.abs(np.array(eef) - st_eef[:len(eef)]).max()) if eef else 0.0, cand0_dev=float(np.abs(c0[0] - st_act[kt]).max()),
                            wrist_hash=md5(task.obs["robot0_eye_in_hand_image"]), agent_hash=md5(task.obs["agentview_image"])))
            if log[-1]["cand0_dev"] == 0.0: break
        wr_used = task.obs["robot0_eye_in_hand_image"].copy()
        C = [c0] + [gen(1000 * tid + 17 * init + t + OFF * s) for s in range(1, N_CAND)]
        pi0, pl0 = C[0][2], C[0][3]
        inv_img = max(float(np.abs(c[2] - pi0).max()) for c in C); inv_lang = max(float(np.abs(c[3] - pl0).max()) for c in C)
        bit_same = all(np.array_equal(c[2], pi0) and np.array_equal(c[3], pl0) for c in C)
        chunk_dev = [float(np.abs(C[s][0].astype(np.float32) - old["cand_chunk"][s]).max()) for s in range(N_CAND)]
        lat_dev = [float(np.abs(C[s][1] - old["cand_latent"][s]).max()) for s in range(N_CAND)]
        match = all(d == 0.0 for d in chunk_dev + lat_dev)
        assert pi0.shape[0] == 128, pi0.shape
        agg6144 = np.concatenate([pi0[:64].mean(0), pi0[64:].mean(0), pl0.mean(0)]).astype(np.float32)
        agg2048 = np.concatenate([pi0, pl0]).mean(0).astype(np.float32)
        np.savez_compressed(sub / f"o{o:03d}.npz", pre_img=pi0.astype(np.float32), pre_lang=pl0.astype(np.float32), agg6144=agg6144, agg2048=agg2048)
        cause = "정상" if match else ("후보0 정확 일치 실패(분기 관측 렌더 잡음 추정)" if log[-1]["cand0_dev"] != 0.0 else "후보0 일치·다른 후보 불일치(원인 미상)")
        rec = dict(order=o, task=r.task, init=init, k=kt, src=src, tries=tries, try_log=log, n_wrist_variants=len({l["wrist_hash"] for l in log}),
                   n_agent_variants=len({l["agent_hash"] for l in log}), prefix_bit_identical_8seeds=bit_same, prefix_maxdiff_img=inv_img, prefix_maxdiff_lang=inv_lang,
                   cand_chunk_dev=chunk_dev, cand_latent_dev=lat_dev, match_stored=match, cause=cause, n_lang_tokens=int(pl0.shape[0]),
                   prefix_absmax=float(max(np.abs(pi0).max(), np.abs(pl0).max())), sec=round(time.time() - t0, 1))
        open(fout, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[o{o}] {r.task} i{init} 시도 {tries} | prefix 8시드 동일 {bit_same} | 기존 후보 일치 {match} (청크 최대차 {max(chunk_dev):.2g}, latent {max(lat_dev):.2g}) | {cause} | {rec['sec']}s", flush=True)
    if task is not None: task.close()
    tap.close(); print(f"총 {time.time() - t_all:.0f}s")

if __name__ == "__main__":
    main()
