"""전체 에피소드 영상: 에피소드 시작 -> 분기 시점(저장 행동 재생, 원래 에피소드와 동일) -> 두 갈래를 과제 끝(성공 또는 max_steps)까지.
  왼쪽: 원래 π0.5 (시드 규칙, 10스텝마다 호출)  /  오른쪽: 첫 닫힘 전까지 매 호출 guidance(λ, cf Predictor LOTO 모델) -> 이후 원래 π0.5.
매 호출: Head T 점수(현재 latent, LOTO 헤드), Predictor 예측 미래 Failure Score(실행할 청크 기준) 표시. 기존 파일 수정 없음. 출력 figures/guidance_full/."""
import argparse, json
import numpy as np, torch, imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import tc_collect as TC
from tc_collect import HERE, P2, snapshot2, restore2, LiberoTask, TokenTap, make_vla
import tc_train_v2reg as RG
FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--orders", required=True); ap.add_argument("--lam", type=float, default=32.0); ap.add_argument("--cfname", default="mean_all_mse"); args = ap.parse_args()
    OUT = HERE / "figures/guidance_full"; OUT.mkdir(parents=True, exist_ok=True); S = TC.build_pool(); H = TC.build_heads(); vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); models = {}; summary = []
    eps = {}
    for src in ("stage2_A", "stage3_A"):
        for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
            if l.strip(): r = json.loads(l); eps[(src, r["suite"], r["task"], r["init"])] = r["success"]
    def predictor(tn, p6):
        if tn not in models:
            ck = torch.load(HERE / f"results_cf_train/model_{args.cfname}_{tn.replace('/', '_')}.pt"); net = RG.Net(ck["d"]).cuda(); net.load_state_dict(ck["state"]); net.eval(); models[tn] = (net, {k: v.float().cuda() for k, v in ck["prm"].items()}, ck["ym"], ck["ys"])
        net, m, ym, ys = models[tn]; zp = ((torch.tensor(p6, device="cuda") - m["pm"]) / m["ps"]) @ m["V"].T
        return lambda a: net((torch.cat([zp.expand(a.shape[0], -1), a[:, :50].reshape(a.shape[0], -1)], 1) - m["xm"]) / m["xs"]) * ys + ym
    for o in [int(x) for x in args.orders.split(",")]:
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); tn = r.task; h = H[tn]
        st = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz")["actions"]; orig_ok = eps.get((r.src, suite, tid, init))
        task = LiberoTask(suite, tid); task.reset(init); frame = lambda: np.concatenate([task.obs["agentview_image"][::-1, ::-1], task.obs["robot0_eye_in_hand_image"][::-1, ::-1]], 1)
        pre = [(frame(), dict(phase="분기 전 (원래 정책과 동일)"))]; t0 = 10 * kt
        for k in range(kt):
            for j in range(10): task.step(st[k, j]); pre.append((frame(), dict(phase="분기 전 (원래 정책과 동일)")))
        snap = snapshot2(task); runs = {}
        for name, lam in (("원래 π0.5", 0.0), (f"guidance λ={args.lam:g}", args.lam)):
            restore2(task, snap); t = t0; fr = []; gl = []; ok = False; closed = False; info = {}
            while t < task.max_steps:
                ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(); bb = vla.batch_for(ag, wr, task.state8(), task.language)
                noise = torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(1000 * tid + 17 * init + t)); tap.reset()
                base = vla.denoise(bb, noise, [], None); g = tap.pop(want_steps=("all",)); pi, pl = g["pre_img"].float().cpu().numpy(), g["pre_lang"].float().cpu().numpy()
                x = g["suf_all"].float().cpu().numpy().mean(axis=(0, 1)); headT = float(((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + h["b"])
                sc = predictor(tn, np.concatenate([pi[:64].mean(0), pi[64:].mean(0), pl.mean(0)]).astype(np.float32)); guiding = lam > 0 and not closed
                a = vla.denoise(bb, noise, [(lambda xx, cc: -sc(xx), lam)], None, t_r=50) if guiding else base; tap.reset()
                with torch.no_grad(): pb, pa = (float(sc(torch.tensor(v, dtype=torch.float32, device="cuda"))[0]) for v in (base, a))
                info = dict(phase="guidance 적용 중" if guiding else ("파지 이후: 원래 π0.5" if lam > 0 else "원래 π0.5"), headT=headT, pred_base=pb, pred_used=pa, guiding=guiding)
                a = a[0]
                for j in range(10):
                    task.step(a[j]); gl.append(float(a[j][6])); t += 1; fr.append((frame(), info))
                    if task.success(): ok = True; break
                if ok: break
                closed = closed or P2.first_anchor(gl) is not None
            runs[name] = dict(fr=fr, ok=ok, t_end=t)
            print(f"[o{o}] {tn} i{init} | {name}: 과제 {'성공' if ok else '실패'} (t={t}) | 저장된 원래 에피소드 성공={orig_ok}", flush=True)
        task.close(); summary.append(dict(order=o, task=tn, init=init, orig_episode_success=orig_ok, **{k: v["ok"] for k, v in runs.items()}))
        n = max(len(pre) + len(v["fr"]) for v in runs.values()); f1, f2, f3 = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT, 15)
        wv = imageio.get_writer(OUT / f"o{o:03d}_{suite}_t{tid}_i{init}.mp4", fps=15, codec="libx264", quality=8, macro_block_size=1)
        for i in range(n):
            tiles = []
            for name, v in runs.items():
                seq = pre + v["fr"]; img, inf = seq[min(i, len(seq) - 1)]; done = i >= len(seq) - 1
                im = Image.fromarray(img).resize((img.shape[1] * 3 // 2, img.shape[0] * 3 // 2)); band = 92; cv = Image.new("RGB", (im.width, im.height + band), (27, 36, 51)); cv.paste(im, (0, band)); d = ImageDraw.Draw(cv)
                d.text((10, 4), name, font=f1, fill=(240, 240, 245))
                col = (120, 200, 140) if inf.get("guiding") else (200, 205, 215); d.text((10, 34), inf["phase"], font=f2, fill=col)
                if "headT" in inf: d.text((10, 60), f"Head T(현재 위험) {inf['headT']:+.2f} · 예측 미래 Failure Score {inf['pred_used']:+.2f}" + (f" (수정 전 {inf['pred_base']:+.2f})" if inf.get("guiding") else ""), font=f3, fill=(225, 230, 240))
                if done: d.text((im.width - 190, 6), "과제 성공" if v["ok"] else "과제 실패", font=f1, fill=(120, 200, 140) if v["ok"] else (240, 150, 90))
                tiles.append(np.asarray(cv))
            head = Image.new("RGB", (sum(x.shape[1] for x in tiles), 44), (245, 246, 248)); ImageDraw.Draw(head).text((10, 9), f"{tn} i{init} · '{task_lang(tn)}' · 스텝 {min(i, n - 1)} · 분기(위험 감지) t={t0}", font=f1, fill=(27, 36, 51))
            wv.append_data(np.concatenate([np.asarray(head), np.concatenate(tiles, 1)], 0))
        wv.close()
    json.dump(summary, open(OUT / "summary.json", "w"), ensure_ascii=False, indent=1)

LANG = {}
def task_lang(tn):
    if tn not in LANG:
        s, t = tn.split("/"); from libero.libero import benchmark; LANG[tn] = benchmark.get_benchmark_dict()[s]().get_task(int(t[1:])).language
    return LANG[tn]

if __name__ == "__main__":
    main()
