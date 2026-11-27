"""Best-of-4 파일럿 영상. results_pilot3 에서 후보 간 결과가 갈린 상태만, pilot_bon3 와 같은 재생·분기(snapshot2/restore2)·판정으로 다시 돌려
후보 4개를 2x2 로 나란히 녹화한다. 재생·분기 결과가 pilot_results.jsonl 과 다르면 영상에 '불일치'로 표시한다. 기존 파일은 읽기만 한다.
출력 figures/pilot_bon/."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, pandas as pd
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import pilot_bon as PB, pilot_bon2 as P2
from restore_fix import snapshot2, restore2
from fasi.envs.libero_env import LiberoTask
from conditions import StateLogger
from token_tap import TokenTap
from vla_setup import make_vla
OUT = HERE / "figures/pilot_bon"; OUT.mkdir(parents=True, exist_ok=True)
FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
JOBS = [(0, "i"), (18, "i"), (23, "i"), (1, "ii"), (7, "ii"), (22, "ii")]   # 결과가 섞인 상태와 그 조건
CN = {"i": "앞 10스텝만 교체", "ii": "후보 시드 유지"}
R = {r["i"]: r for r in map(json.loads, (HERE / "results_pilot3/pilot_results.jsonl").read_text().splitlines())}
SC = pd.read_csv(HERE / "results_candscore/candidate_scores.csv")
O = pd.read_csv(HERE / "results_pilot3/candidate_order.csv")

def frame(task): return task.obs["agentview_image"][::-1, ::-1].copy()

def rollout(vla, tap, task, first_chunk, tid, init, t_start, off):
    """P2.rollout 과 같은 실행·종료·판정, 매 스텝 프레임만 추가"""
    log = StateLogger(task); g, t, a = [], t_start, first_chunk; done = False; fr = [frame(task)]
    while t < task.max_steps:
        for j in range(10):
            task.step(a[j]); g.append(float(a[j][6])); t += 1; log.record(t); fr.append(frame(task))
            if task.success(): done = True; break
        if done: break
        fa = P2.first_anchor(g)
        if fa is not None and t - (t_start + fa) >= 66: break
        if fa is None and t - t_start >= P2.W_CLOSE: break
        a = PB.policy(vla, tap, task, 1000 * tid + 17 * init + t + off)
    p = log.pack(); T = p["obj_touch"]; H = T & ~p["obj_support"]
    res, tc = P2.judge2(np.array(g), T, H)
    if done and res != "정상파지" and H.any(): res = "정상파지(성공종료)"
    return res, fr

def tile(img, lines, ok, scale=2):
    im = Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
    W = im.width; band = 74; c = Image.new("RGB", (W, im.height + band), (27, 36, 51)); c.paste(im, (0, band))
    d = ImageDraw.Draw(c); f1 = ImageFont.truetype(FONT, 24); f2 = ImageFont.truetype(FONT, 20)
    d.text((10, 6), lines[0], font=f1, fill=(120, 200, 140) if ok else (240, 150, 90)); d.text((10, 40), lines[1], font=f2, fill=(220, 225, 235))
    return np.asarray(c)

def main():
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None; log = []
    for i, cond in JOBS:
        r = R[i]; suite, tid = r["task"].split("/")[0], int(r["task"].split("/t")[1]); init = r["init"]; kt = r["k_trig"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        task.reset(init); t = 0
        for k in range(kt):
            a = PB.policy(vla, tap, task, 1000 * tid + 17 * init + t)
            for j in range(10): task.step(a[j]); t += 1
        assert t == r["t_trig"]
        cands = [PB.policy(vla, tap, task, 1000 * tid + 17 * init + t + PB.OFF * s) for s in range(4)]; snap = snapshot2(task)
        outs = []
        for s in range(4):
            restore2(task, snap); res, fr = rollout(vla, tap, task, cands[s], tid, init, t, 0 if cond == "i" else PB.OFF * s)
            outs.append((res, fr))
        sc = SC[SC.i == i].sort_values("cand").score.tolist(); pick = int(np.argmin(sc))
        match = [outs[s][0] == r["results"][f"{s}{cond}"] for s in range(4)]
        n = max(len(fr) for _, fr in outs); hold = 10
        tiles_all = []
        for s, (res, fr) in enumerate(outs):
            ok = res.startswith("정상파지"); tag = ("첫 파지 성공 · " if ok else "첫 파지 실패 · ") + res + ("" if match[s] else " [파일럿과 불일치]")
            sub = f"후보 {s}{' (기본)' if s == 0 else ''} · Ours {sc[s]:.3f}{' ← Ours 선택' if s == pick else ''}"
            tiles_all.append([tile(fr[min(k, len(fr) - 1)], (tag, sub), ok) for k in range(n + hold)])
        name = f"{r['task'].replace('/', '_')}_i{init}_{cond}"
        w = imageio.get_writer(OUT / f"{name}.mp4", fps=10, codec="libx264", quality=8, macro_block_size=1)
        for k in range(n + hold):
            T = tiles_all; top = np.concatenate([T[0][k], T[1][k]], 1); bot = np.concatenate([T[2][k], T[3][k]], 1); g = np.concatenate([top, bot], 0)
            hdr = Image.new("RGB", (g.shape[1], 56), (247, 246, 242)); d = ImageDraw.Draw(hdr)
            d.text((12, 12), f"{r['task']} i{init} · 발동 t={t} · {CN[cond]} · 스텝 {t + min(k, n - 1)}", font=ImageFont.truetype(FONT, 26), fill=(27, 36, 51))
            w.append_data(np.concatenate([np.asarray(hdr), g], 0))
        w.close()
        rec = dict(i=i, task=r["task"], init=init, cond=cond, results=[o[0] for o in outs], match_pilot=match, ours_pick=pick, file=f"{name}.mp4")
        log.append(rec); print(rec, flush=True)
    (OUT / "videos.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    task.close(); tap.close()

if __name__ == "__main__":
    main()
