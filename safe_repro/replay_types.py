"""실패 유형별 성공·실패 롤아웃 영상. 저장된 행동 시드로 시뮬레이터를 다시 돌린다 (새 데이터 수집 아님).
점수는 results_diag/loto_scores.csv (그 과제를 보지 않은 Ours) 를 그대로 읽는다. 임계값·경보는 그리지 않는다.
재생이 저장 궤적과 1 mm 넘게 갈라지거나 결과가 다르면 다음 후보로 넘어가고, 끝내 못 찾으면 표시하고 남긴다."""
from __future__ import annotations
import os, sys, json, time
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
for p in (HERE, ROOT / "xattn_detector", ROOT / "safe_detector", ROOT / "reward_guidance"): sys.path.insert(0, str(p))
import imageio.v2 as imageio, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "NanumGothic"; plt.rcParams["axes.unicode_minus"] = False
import jb; jb.enter()
from fasi.envs.libero_env import LiberoTask
from vla_setup import make_vla

EXEC, DIV = 10, 1e-3
DATA, RD, OUT = HERE / "data/stage2_A", HERE / "results_diag", HERE / "figures/replay_types"
PLAN = [("libero_goal/t2", "목표물_한번도_못잡음", "못잡음"), ("libero_goal/t2", "잡음", "성공"),
        ("libero_spatial/t9", "잡았다가_놓침", "잡았다가놓침"), ("libero_spatial/t9", "목표물_한번도_못잡음", "못잡음"),
        ("libero_spatial/t9", "잡음", "성공"),
        ("libero_object/t0", "잡은채_미완료", "잡은채미완료"), ("libero_object/t0", "잡음", "성공")]

def severe(ev):
    parts = []
    for c, d in (("C1_grasp_empty_close", 30), ("C4_object_tipped", 10), ("C3_nontarget_contact", 10)):
        e = ev[(ev.cond == c) & (ev.dur >= d)].copy(); e["t"] = e.step + d; parts.append(e)
    e = ev[(ev.cond == "C6_joint_limit") & (ev.nth == 2)].copy(); e["t"] = e.step + 3; parts.append(e)
    s = pd.concat(parts).sort_values("t").groupby(["task", "init"]).first().reset_index()
    return s[["task", "init", "t", "cond"]].rename(columns={"t": "t_sev", "cond": "sev_cond"})

KOR = {"C1_grasp_empty_close": "빈손 닫힘 지속", "C4_object_tipped": "물체 기울어짐", "C3_nontarget_contact": "비목표 접촉", "C6_joint_limit": "관절 한계 반복"}

def replay(vla, task, tid, init):
    task.reset(init); t, ok, eef, fr = 0, False, [], []
    while t < task.max_steps:
        ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        b = vla.batch_for(ag, wr, task.state8(), task.language)
        g = torch.Generator().manual_seed(1000 * tid + 17 * init + t)
        a = vla.denoise(b, torch.randn((1, vla.C, vla.A), generator=g), [], None)[0]
        for j in range(EXEC):
            task.step(a[j]); t += 1; eef.append(task.eef().copy())
            fr.append(np.concatenate([task.obs["agentview_image"][::-1], task.obs["robot0_eye_in_hand_image"][::-1]], 1).copy())
            if task.success(): ok = True; break
        if ok: break
    return ok, np.asarray(eef), fr

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sc = pd.read_csv(RD / "loto_scores.csv"); pg = pd.read_csv(RD / "types_progress_stage2_A.csv")
    pg = pg.merge(severe(pd.read_csv(RD / "target_events_stage2_A.csv")), how="left")
    vla = make_vla(batch=1); report = []; task = cur = None
    for tname, stage, short in PLAN:
        suite, tid = tname.split("/t"); tid = int(tid)
        cand = pg[(pg.task == tname) & (pg.stage == stage) & (pg.fail == (0 if stage == "잡음" else 1))].sort_values("init")
        if cur != tname:
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = tname
        best = None
        for _, c in cand.head(4).iterrows():
            t0 = time.time(); ok, eef, fr = replay(vla, task, tid, int(c.init))
            es = np.load(DATA / f"{suite}_t{tid}_i{int(c.init)}.npz")["eef"]; n = min(len(eef), len(es))
            d = np.abs(eef[:n] - es[:n]).max(1); over = np.nonzero(d > DIV)[0]
            fd = int(over[0]) if len(over) else None; same = (not ok) == bool(c.fail)
            print(f"  {tname} i{int(c.init)} [{short}] 결과 {'일치' if same else '불일치'} 갈라짐 {fd} ({time.time()-t0:.0f}s)", flush=True)
            item = (c, fr, fd, same)
            if same and fd is None: best = item; break
            if best is None or (same and not best[3]) or (same == best[3] and (fd or 1e9) > (best[2] or 1e9)): best = item
        c, fr, fd, same = best; init = int(c.init); T = len(fr)
        s = sc[(sc.task == tname) & (sc.init == init)].sort_values("k"); xs, ys = s.k.values * EXEC, s.score.values
        ref = sc[(sc.task == tname)]
        fig = plt.figure(figsize=(12.0, 4.6), dpi=100)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.12, left=0.01, right=0.975, top=0.86, bottom=0.12)
        axi = fig.add_subplot(gs[0]); axi.axis("off"); im = axi.imshow(fr[0]); ax = fig.add_subplot(gs[1])
        for y, col in ((0, "#2e86c1"), (1, "#c0392b")):      # 같은 과제 다른 에피소드들 (배경)
            for _, h in ref[ref.y == y].groupby("init"):
                ax.plot(h.k.values * EXEC, h.score.values, color=col, lw=0.5, alpha=0.18)
        ax.plot([], [], color="#2e86c1", lw=1, alpha=0.6, label="같은 과제 성공들"); ax.plot([], [], color="#c0392b", lw=1, alpha=0.6, label="같은 과제 실패들")
        line, = ax.plot([], [], color="k", lw=2.2, label="이 에피소드 (Ours)")
        now = ax.axvline(0, color="#555", lw=1.0)
        marks = [(c.first_hold, "첫 파지", "#1f8a4c"), (c.lost, "놓침", "#8e44ad"), (c.t_sev, KOR.get(c.sev_cond, "심각 사건"), "#e67e22")]
        marks = [(float(t), l, col) for t, l, col in marks if pd.notna(t) and t <= T]
        for t, l, col in marks: ax.axvline(t, color=col, lw=1.4, ls="--"); ax.text(t + 2, 0.97, l, color=col, fontsize=8, rotation=90, va="top", transform=ax.get_xaxis_transform())
        if fd is not None: ax.axvspan(fd, T, color="#999", alpha=0.15); ax.text(fd + 2, 0.03, "재생이 저장 궤적과 갈라진 구간", fontsize=7, color="#555", transform=ax.get_xaxis_transform())
        ax.set_xlim(-5, max(T, 60) + 5); ax.set_ylim(ref.score.quantile(0.005) - 0.3, ref.score.quantile(0.995) + 0.3)
        ax.set_xlabel("환경 스텝", fontsize=9); ax.set_ylabel("Ours 점수 (높을수록 실패 쪽, 이 과제를 보지 않은 머리)", fontsize=8.5)
        ax.grid(alpha=0.2); ax.legend(fontsize=7.5, loc="lower right"); ttl = fig.suptitle("", fontsize=11); frames = []
        for st in range(1, T + 1):
            k = min((st - 1) // EXEC, len(xs) - 1); im.set_data(fr[st - 1]); line.set_data(xs[:k + 1], ys[:k + 1]); now.set_xdata([st, st])
            ttl.set_text(f"{tname} init {init} — {'성공' if not c.fail else '실패: ' + short} · 스텝 {st}/{T}" + ("" if same else "  ** 재생 결과가 저장과 다름"))
            fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        mp4 = OUT / f"{'S' if not c.fail else 'F'}_{short}_{suite}_t{tid}_i{init}.mp4"
        imageio.mimsave(mp4, frames, fps=20, macro_block_size=1); print(f"    -> {mp4}", flush=True)
        report.append(dict(file=mp4.name, task=tname, init=init, type=short, same_outcome=bool(same), first_diverge_step=fd, steps=T,
                           first_hold=None if pd.isna(c.first_hold) else float(c.first_hold), lost=None if pd.isna(c.lost) else float(c.lost),
                           severe=None if pd.isna(c.t_sev) else float(c.t_sev)))
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
