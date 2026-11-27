"""골라낸 val_unseen 롤아웃을 결정적으로 재생하고, 실패 점수를 프레임에 맞춰 같이 그린다.

수집 때 영상은 남기지 않았다 (`collect_safe.py` 는 은닉상태와 행동만 저장한다). 그래서 영상은 같은
노이즈 시드로 시뮬레이터를 다시 돌려서 만든다. 문제는 **재생이 저장된 궤적과 같다는 보장이 없다**는
것이다 -- 2단계 수집 때 같은 시드로 다시 돌린 360개 중 32개(8.9%)의 성패가 뒤집혔다. bf16 커널 잡음이
궤적으로 증폭되기 때문이다.

그래서 에피소드마다 저장된 end-effector 궤적과 비교해 최대 |Δ| 를 재고, 기준(1 mm)을 넘으면 DIVERGED
로 표시한다. DIVERGED 인 영상은 '점수가 매겨진 그 롤아웃'이 아니므로 그렇게 적는다. 점수는 다시
계산하지 않는다 -- `curves.py` 가 저장한 seed 0 점수를 그대로 읽는다.

동기화: 환경 스텝 s 를 지배하는 호출은 10*floor(s/10) 에 발행된 것이다. 곡선은 현재 스텝까지만 그린다.

    conda activate fasi
    python safe_repro/replay_video.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT / "xattn_detector", ROOT / "safe_detector", ROOT / "reward_guidance"):
    sys.path.insert(0, str(p))

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

import jb  # noqa: E402

jb.enter()

from fasi.envs.libero_env import LiberoTask  # noqa: E402

from vla_setup import make_vla  # noqa: E402

EXEC = 10
DIVERGE_M = 1e-3
SHOW = ("SAFE-MLP", "SAFE-LSTM", "Head T (suf_mean)", "clock (시계)")
COL = dict(zip(SHOW, ("#c0392b", "#e67e22", "#1f8a4c", "#7f8c8d")))
STY = dict(zip(SHOW, ("-", "-", "-", ":")))
# CSV 안의 탐지기 이름은 그대로 두고(기존 결과 파일 보존) 화면에 찍는 이름만 바꾼다.
DISP = {d: d for d in SHOW} | {"Head T (suf_mean)": "Ours", "Head T (같은 칸)": "Ours (같은 칸)"}

# 고른 근거는 `curves.py` 가 뽑은 교차 시점이다. 네 가지 상황을 하나씩 고른다.
CASES = [
    ("libero_goal", 2, 36, "셋 다 울리지만 시점이 다르다 (Ours 60 / LSTM 190 / MLP 280)"),
    ("libero_goal", 2, 28, "성공 -- 아무도 안 울린다"),
    ("libero_spatial", 9, 28, "LSTM 만 울린다 (80 스텝)"),
    ("libero_object", 0, 6, "아무도 안 울린다 -- 임계값이 과제를 못 넘는 경우"),
]


def thumb(img, k=128):
    s = img.shape[0] // k
    return img[:: max(s, 1), :: max(s, 1)][:k, :k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default=str(HERE / "figures/curves_val_unseen.csv.gz"))
    ap.add_argument("--norm", default=str(HERE / "figures/curves_norm.json"))
    ap.add_argument("--data", default=str(HERE / "data/stage2_A"))
    ap.add_argument("--out", default=str(HERE / "figures/replay"))
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--cases", default="", help="'suite:tid:init:설명' 쉼표 목록. 비우면 CASES")
    args = ap.parse_args()

    cases = CASES
    if args.cases:
        cases = []
        for c in args.cases.split(","):
            su, ti, ini, why = c.split(":", 3)
            cases.append((su, int(ti), int(ini), why))

    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cur_df = pd.read_csv(args.curves)
    norm = json.loads(Path(args.norm).read_text())
    data = Path(args.data)

    vla = make_vla(batch=1)
    report, task, cur = [], None, None

    for suite, tid, init, why in cases:
        name = f"{suite}_t{tid}_i{init}"
        g = f"{suite}/t{tid}"
        sub = cur_df[(cur_df.task == g) & (cur_df.init == init)]
        if sub.empty:
            print(f"  {name}: 점수 없음 (val_unseen 아님) -- 건너뜀", flush=True)
            continue
        ser = {d: sub[sub.detector == d].sort_values("call") for d in SHOW}
        success_lbl = int(sub.success.iloc[0])

        if cur != (suite, tid):
            if task is not None:
                task.close()
            task = LiberoTask(suite, tid)
            cur = (suite, tid)
        t0 = time.time()
        task.reset(init)

        t, ok = 0, False
        eef, ag_all, wr_all = [], [], []
        while t < task.max_steps:
            ag = task.obs["agentview_image"][::-1, ::-1].copy()
            wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
            b = vla.batch_for(ag, wr, task.state8(), task.language)
            gnoise = torch.Generator().manual_seed(1000 * tid + 17 * init + t)
            a = vla.denoise(b, torch.randn((1, vla.C, vla.A), generator=gnoise), [], None)[0]
            for j in range(EXEC):
                task.step(a[j])
                t += 1
                eef.append(task.eef().copy())
                ag_all.append(task.obs["agentview_image"][::-1].copy())
                wr_all.append(task.obs["robot0_eye_in_hand_image"][::-1].copy())
                if task.success():
                    ok = True
                    break
            if ok:
                break

        # ---- 저장된 궤적과의 일치
        z = np.load(data / f"{name}.npz")
        es = z["eef"]
        eef = np.asarray(eef)
        n = min(len(eef), len(es))
        d = np.abs(eef[:n] - es[:n]).max(1)
        diverged = float(d.max()) > DIVERGE_M
        over = np.nonzero(d > DIVERGE_M)[0]
        first_div = int(over[0]) if len(over) else None    # 어디서부터 갈라지는가 -- 경보 시점과 비교하려면 필요
        same = bool(ok) == bool(success_lbl)
        report.append(dict(name=name, why=why, steps_replay=len(eef), steps_stored=len(es),
                           same_outcome=same, d_max=float(d.max()), diverged=diverged,
                           first_diverge_step=first_div))
        tag = f"DIVERGED@{first_div}" if diverged else "OK"
        print(f"  {name:22s} 길이 {len(eef)}/{len(es)}  결과 {'일치' if same else '불일치'}  "
              f"|Δeef| 최대 {d.max():.2e} m  {tag}  ({time.time()-t0:.0f}s)", flush=True)

        # ---- 정규화 점수와 교차 시점
        T = len(ag_all)
        norm_s, cross = {}, {}
        for dn in SHOW:
            s = ser[dn].score.values
            v = (s - norm[dn]["thr"]) / norm[dn]["scale"]
            norm_s[dn] = v
            h = np.nonzero(v >= 0)[0]
            cross[dn] = int(h[0]) * EXEC if len(h) else None

        xs = np.arange(len(norm_s[SHOW[0]])) * EXEC
        ylo = min(v.min() for v in norm_s.values()) - 0.15
        yhi = max(0.25, max(v.max() for v in norm_s.values()) + 0.15)

        # ---- 영상: 왼쪽 카메라 두 장, 오른쪽 점수
        fig = plt.figure(figsize=(12.0, 4.6), dpi=100)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.12,
                              left=0.01, right=0.975, top=0.86, bottom=0.12)
        axi = fig.add_subplot(gs[0]); axi.axis("off")
        im = axi.imshow(np.concatenate([ag_all[0], wr_all[0]], 1))
        axs = fig.add_subplot(gs[1])
        lines = {}
        for dn in SHOW:
            lines[dn], = axs.plot([], [], lw=1.7, ls=STY[dn], color=COL[dn], label=DISP[dn])
        axs.axhline(0.0, color="k", ls="--", lw=1.1)
        now = axs.axvline(0, color="#555", lw=1.0, alpha=0.7)
        axs.set_xlim(-5, T + 5); axs.set_ylim(ylo, yhi)
        axs.set_xlabel("환경 스텝", fontsize=9); axs.set_ylabel("정규화 점수  (0 = 5% 오경보 경보선)", fontsize=9)
        axs.tick_params(labelsize=8); axs.grid(alpha=0.2)
        axs.legend(fontsize=7.5, loc="lower right", ncol=2)
        ttl = fig.suptitle("", fontsize=11)
        fired = set()

        frames = []
        for s in range(1, T + 1):
            k = min((s - 1) // EXEC, len(xs) - 1)
            im.set_data(np.concatenate([ag_all[s - 1], wr_all[s - 1]], 1))
            for dn in SHOW:
                lines[dn].set_data(xs[: k + 1], norm_s[dn][: k + 1])
            now.set_xdata([s, s])
            for dn in SHOW:
                if cross[dn] is not None and s >= cross[dn] and dn not in fired:
                    axs.axvline(cross[dn], color=COL[dn], lw=1.2, alpha=0.6)
                    axs.plot([cross[dn]], [0.0], marker="v", ms=7, color=COL[dn])
                    fired.add(dn)
            al = ", ".join(f"{DISP[dn]} @{cross[dn]}" for dn in SHOW if dn in fired) or "경보 없음"
            ttl.set_text(f"{g} init {init} — {'성공' if success_lbl else '실패'} · "
                         f"스텝 {s}/{T} · 경보: {al}"
                         + ("   ** 재생이 저장 궤적과 갈라짐" if diverged else ""))
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        mp4 = out / f"{'F' if not success_lbl else 'S'}_{name}.mp4"
        imageio.mimsave(mp4, frames, fps=args.fps, macro_block_size=1)
        print(f"    -> {mp4}", flush=True)

        # ---- 정지 패널: 경보 시점 주변 프레임 + 곡선
        marks = sorted({c for c in cross.values() if c is not None} | {0, (T // 2) // EXEC * EXEC, (T - 1) // EXEC * EXEC})
        marks = [m for m in marks if 0 <= m < T][:8]
        fig = plt.figure(figsize=(max(9, 1.6 * len(marks)), 6.6), constrained_layout=True)
        gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1, 1])
        ax = fig.add_subplot(gs[0])
        for dn in SHOW:
            ax.plot(xs, norm_s[dn], lw=1.8, ls=STY[dn], color=COL[dn], label=DISP[dn])
            if cross[dn] is not None:
                ax.axvline(cross[dn], color=COL[dn], lw=1.2, alpha=0.6)
        ax.axhline(0.0, color="k", ls="--", lw=1.1)
        for m in marks:
            ax.axvline(m, color="#5A6A74", lw=0.6, alpha=0.4)
        ax.set_ylabel("정규화 점수"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.2)
        ax.set_title(f"{g} init {init} — {'성공' if success_lbl else '실패'} ({T} 스텝) · {why}\n"
                     f"재생 |Δeef| 최대 {d.max():.1e} m {'** DIVERGED' if diverged else ''}", fontsize=10)
        for row, src, lab in ((1, ag_all, "agentview"), (2, wr_all, "wrist")):
            axf = fig.add_subplot(gs[row]); axf.axis("off")
            axf.imshow(np.concatenate([thumb(src[min(m, T - 1)]) for m in marks], 1))
            axf.set_xticks([64 + 128 * i for i in range(len(marks))])
            axf.set_xticklabels([str(m) for m in marks], fontsize=7)
            axf.tick_params(axis="x", length=0, pad=1)
            axf.set_ylabel(lab, fontsize=8)
        png = out / f"panel_{'F' if not success_lbl else 'S'}_{name}.png"
        fig.savefig(png, dpi=140); plt.close(fig)
        print(f"    -> {png}", flush=True)

    if task is not None:
        task.close()
    (out / "replay_check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n=== 재생 일치 (기준 {DIVERGE_M} m) ===")
    for r in report:
        print(f"  {r['name']:22s} {r['steps_replay']}/{r['steps_stored']:<4d} "
              f"{'결과 일치' if r['same_outcome'] else '결과 불일치'}  "
              f"|Δeef| {r['d_max']:.2e}  {'DIVERGED' if r['diverged'] else 'OK'}")


if __name__ == "__main__":
    main()
