"""guidance 롤아웃 영상 재현: tc_guidance_mix 와 같은 상태·시드·조건으로 다시 실행하며 프레임(정면|손목) 기록. 조건 4개를 가로로 나란히.
재현 결과(첫 파지 라벨)가 기록과 다르면 영상에 표시. 기존 파일 수정 없음. 출력 figures/guidance/<tag>/."""
import argparse, json
import numpy as np, torch, imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import tc_collect as TC
from tc_collect import HERE, P2, LiberoTask, StateLogger, TokenTap, make_vla
import tc_train_v2reg as RG
FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
CN = {"base": "기본 π0.5", "g2": "guidance λ=2", "g8": "guidance λ=8", "g32": "guidance λ=32", "rand8": "무작위 방향 λ=8", "rand32": "무작위 방향 λ=32"}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--orders", required=True); ap.add_argument("--conds", default="base,g8,g32,rand32"); ap.add_argument("--src", default="pilot")
    ap.add_argument("--model", default="mix"); ap.add_argument("--cfname", default="mean_all_mse"); args = ap.parse_args()
    OUT = HERE / "figures/guidance" / args.src; OUT.mkdir(parents=True, exist_ok=True); S = TC.build_pool()
    REC = {(json.loads(l)["order"], json.loads(l)["cond"]): json.loads(l) for l in (HERE / f"results_tc_guidance_mix/{args.src}/results.jsonl").read_text().splitlines()}
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); models = {}
    def predictor(tn, p6):
        if tn not in models:
            f = f"results_cf_train/model_{args.cfname}_{tn.replace('/', '_')}.pt" if args.model == "cf" else f"results_tc_mixtrain/model_first_with_scripted_{tn.replace('/', '_')}.pt"
            ck = torch.load(HERE / f); net = RG.Net(ck["d"]).cuda(); net.load_state_dict(ck["state"]); net.eval(); models[tn] = (net, {k: v.float().cuda() for k, v in ck["prm"].items()}, ck["ym"], ck["ys"])
        net, m, ym, ys = models[tn]; zp = ((torch.tensor(p6, device="cuda") - m["pm"]) / m["ps"]) @ m["V"].T
        return lambda a: net((torch.cat([zp.expand(a.shape[0], -1), a[:, :50].reshape(a.shape[0], -1)], 1) - m["xm"]) / m["xs"]) * ys + ym
    for o in [int(x) for x in args.orders.split(",")]:
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); st = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz")["actions"]
        task = LiberoTask(suite, tid); runs = {}
        for cond in args.conds.split(","):
            task.reset(init)
            for k in range(kt):
                for j in range(10): task.step(st[k, j])
            t0 = 10 * kt; t = t0; log = StateLogger(task); gl = []; ok = False; closed = False; fr = []
            frame = lambda: np.concatenate([task.obs["agentview_image"][::-1, ::-1], task.obs["robot0_eye_in_hand_image"][::-1, ::-1]], 1)
            fr.append((frame(), "유도 중" if cond != "base" else ""))
            w = torch.tensor(np.random.default_rng(o).standard_normal(350), dtype=torch.float32, device="cuda")
            while t < task.max_steps:
                ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(); bb = vla.batch_for(ag, wr, task.state8(), task.language)
                noise = torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(1000 * tid + 17 * init + t)); tap.reset()
                base = vla.denoise(bb, noise, [], None); g = tap.pop(want_steps=("all",)); pi, pl = g["pre_img"].float().cpu().numpy(), g["pre_lang"].float().cpu().numpy()
                c = cond if not closed else "base"
                if c == "base": a = base
                elif c.startswith("rand"): a = vla.denoise(bb, noise, [(lambda x, cc: (x[:, :50].reshape(x.shape[0], -1) * w).sum(1), float(c[4:]))], None, t_r=50); tap.reset()
                else:
                    sc = predictor(r.task, np.concatenate([pi[:64].mean(0), pi[64:].mean(0), pl.mean(0)]).astype(np.float32))
                    a = vla.denoise(bb, noise, [(lambda x, cc: -sc(x), float(c[1:]))], None, t_r=50); tap.reset()
                a = a[0]
                for j in range(10):
                    task.step(a[j]); gl.append(float(a[j][6])); t += 1; log.record(t); fr.append((frame(), "유도 중" if c != "base" else ("유도 종료(닫힘 후)" if cond != "base" else "")))
                    if task.success(): ok = True; break
                if ok: break
                fa = P2.first_anchor(gl); closed = fa is not None
                if fa is not None and t - (t0 + fa) >= 66: break
                if fa is None and t - t0 >= P2.W_CLOSE: break
            p = log.pack(); Tt = p["obj_touch"]; Hh = Tt & ~p["obj_support"]; res, tc = P2.judge2(np.array(gl), Tt, Hh)
            if ok and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
            ref = REC.get((o, cond), {}).get("result"); runs[cond] = dict(fr=fr, res=res, match=ref is None or (res.startswith("정상파지") == ref.startswith("정상파지")), ref=ref, tc=tc, ok=ok)
            print(f"[o{o}] {cond}: {res} (기록 {ref})", flush=True)
        task.close(); n = max(len(v["fr"]) for v in runs.values()); f1, f2 = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 16)
        wv = imageio.get_writer(OUT / f"o{o:03d}_{suite}_t{tid}_i{init}.mp4", fps=10, codec="libx264", quality=8, macro_block_size=1)
        for i in range(n):
            tiles = []
            for cond, v in runs.items():
                img, note = v["fr"][min(i, len(v["fr"]) - 1)]; im = Image.fromarray(img); band = 64; cv = Image.new("RGB", (im.width, im.height + band), (27, 36, 51)); cv.paste(im, (0, band)); d = ImageDraw.Draw(cv)
                good = v["res"].startswith("정상파지"); d.text((8, 4), f"{CN[cond]}", font=f1, fill=(240, 240, 245))
                d.text((8, 32), f"첫 파지: {v['res']}" + (" · 과제 성공" if v["ok"] else "") + ("" if v["match"] else f" (기록 {v['ref']}와 불일치)") + (f" · {note}" if note else ""), font=f2, fill=(120, 200, 140) if good else (240, 150, 90))
                tiles.append(np.asarray(cv))
            head = Image.new("RGB", (sum(x.shape[1] for x in tiles), 40), (245, 246, 248)); ImageDraw.Draw(head).text((10, 8), f"{r.task} i{init} · 분기 t={10 * kt} · 스텝 +{i} · 왼쪽부터 {' / '.join(CN[c] for c in runs)}", font=f1, fill=(27, 36, 51))
            wv.append_data(np.concatenate([np.asarray(head), np.concatenate(tiles, 1)], 0))
        wv.close()

if __name__ == "__main__":
    main()
