"""타깃 분석 영상: results_tc_target/video_cases.csv 의 상태마다 성공 후보 s 와 실패 후보 f 를 위아래로 나란히 (정면 | 손목).
r4 와 같은 재생(저장 행동 개루프, 후보0 정확 일치까지 최대 10회) -> snapshot2 -> 후보별 restore2 후 실행. 각 호출 시점의 Ours 점수 표시.
재현 결과(첫 파지 라벨, 점수)가 저장 기록과 다르면 영상에 '불일치' 표시. 기존 파일은 읽기만. 출력 figures/tc_target/."""
import json, os
import numpy as np, pandas as pd, torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import tc_collect as TC
from tc_collect import HERE, P2, snapshot2, restore2, LiberoTask, StateLogger, TokenTap, make_vla, OFF
OUT = HERE / "figures/tc_target"; OUT.mkdir(parents=True, exist_ok=True); FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
H = np.load(HERE / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
REC = {}
for f in ("results_tc_r3/full/states.jsonl", "results_tc_r4/full/states.jsonl"):
    for l in (HERE / f).read_text().splitlines():
        r = json.loads(l)
        if f.startswith("results_tc_r4") or r["order"] in v20: REC[r["order"]] = r
CA = pd.read_csv(HERE / "results_tc_target/video_cases.csv"); POOL = TC.build_pool()
vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2)

def gen(task, seed, tname):
    ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
    bb = vla.batch_for(ag, wr, task.state8(), task.language); tap.reset()
    env, _ = vla.denoise(bb, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
    x = tap.pop(want_steps=("all",))["suf_all"].float().cpu().numpy().mean(axis=(0, 1)).astype(np.float32); h = H[tname]
    return env[0], float(((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + h["b"])

def frames(task): return np.concatenate([task.obs["agentview_image"][::-1, ::-1], task.obs["robot0_eye_in_hand_image"][::-1, ::-1]], 1)

def rollout(task, chunk, tid, init, t0, tname):
    log = StateLogger(task); g, t, a, done = [], t0, chunk, False; fr = [(frames(task), None)]; calls = []
    while t < task.max_steps:
        for j in range(10):
            task.step(a[j]); g.append(float(a[j][6])); t += 1; log.record(t); fr.append((frames(task), calls[-1] if calls else None))
            if task.success(): done = True; break
        if done: break
        fa = P2.first_anchor(g)
        if fa is not None and t - (t0 + fa) >= 66: break
        if fa is None and t - t0 >= P2.W_CLOSE: break
        a, s = gen(task, 1000 * tid + 17 * init + t, tname); calls.append((t - t0, s))
        fr[-1] = (fr[-1][0], calls[-1])
    p = log.pack(); T = p["obj_touch"]; Hh = T & ~p["obj_support"]; res, tc = P2.judge2(np.array(g), T, Hh)
    if done and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
    return res, (None if tc is None else tc), fr, calls

def panel(img, l1, l2, col, scale=2):
    im = Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST); band = 80
    c = Image.new("RGB", (im.width, im.height + band), (27, 36, 51)); c.paste(im, (0, band)); d = ImageDraw.Draw(c)
    d.text((12, 6), l1, font=ImageFont.truetype(FONT, 26), fill=col); d.text((12, 44), l2, font=ImageFont.truetype(FONT, 22), fill=(225, 230, 240)); return np.asarray(c)

task = None; cur = None; summary = []
for _, cs in CA.iterrows():
    o = int(cs.order); r = POOL.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); rec = REC[o]
    z = np.load(HERE / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); st = z["actions"]
    if cur != (suite, tid):
        if task is not None: task.close()
        task = LiberoTask(suite, tid); cur = (suite, tid)
    for tr in range(10):
        task.reset(init)
        for k in range(kt):
            for j in range(10): task.step(st[k, j])
        t = 10 * kt; c0, _ = gen(task, 1000 * tid + 17 * init + t, r.task)
        if np.array_equal(c0, st[kt]): break
    snap = snapshot2(task); out = {}
    for role, s in (("성공 후보", int(cs.s)), ("실패 후보", int(cs.f))):
        restore2(task, snap); ch, _ = gen(task, 1000 * tid + 17 * init + t + OFF * s, r.task) if s else (c0, None)
        restore2(task, snap); res, tc, fr, calls = rollout(task, ch, tid, init, t, r.task)
        stored = rec["result"][s][0]; s10 = calls[0][1] if calls else np.nan; ref10 = rec["fut_score"][s][0][0]
        out[role] = dict(s=s, res=res, tc=tc, fr=fr, calls=calls, ok=(res.startswith("정상파지") == stored.startswith("정상파지")) and abs(s10 - ref10) < 1e-3, stored=stored, s10=s10, ref10=ref10)
    n = max(len(v["fr"]) for v in out.values()); name = f"{cs.kind}_o{o:03d}_{suite}_t{tid}_i{init}"
    w = imageio.get_writer(OUT / f"{name}.mp4", fps=10, codec="libx264", quality=8, macro_block_size=1)
    for i in range(n):
        tiles = []
        for role, v in out.items():
            img, cl = v["fr"][min(i, len(v["fr"]) - 1)]
            l1 = f"{role} {v['s']} · 첫 파지: {v['res']}" + ("" if v["ok"] else " (저장 기록과 불일치)")
            l2 = f"+10 Ours {v['s10']:+.3f}" + (f" · 현재 호출 +{cl[0]} 점수 {cl[1]:+.3f}" if cl else " · 첫 호출 전") + (f" · 첫 닫힘 +{v['tc']}" if v["tc"] is not None else " · 닫힘 없음")
            tiles.append(panel(img, l1, l2, (120, 200, 140) if role == "성공 후보" else (240, 150, 90)))
        head = Image.new("RGB", (tiles[0].shape[1], 56), (245, 246, 248)); ImageDraw.Draw(head).text((12, 12), f"{cs.kind} · {r.task} i{init} · 분기 t={t} · 스텝 +{min(i, n - 1)}", font=ImageFont.truetype(FONT, 26), fill=(27, 36, 51))
        w.append_data(np.concatenate([np.asarray(head)] + tiles, 0))
    w.close()
    for role, v in out.items(): summary.append(dict(video=name, role=role, cand=v["s"], result=v["res"], stored=v["stored"], s10=v["s10"], stored_s10=v["ref10"], match=v["ok"], t_close=v["tc"], calls=[(c, round(x, 3)) for c, x in v["calls"][:6]]))
    print(name, {k: (v["res"], round(v["s10"], 3), v["ok"]) for k, v in out.items()}, flush=True)
if task is not None: task.close()
pd.DataFrame(summary).to_csv(OUT / "videos.csv", index=False)
