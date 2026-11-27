"""같은 롤아웃 위에서 탐지기별 실패 점수 궤적을 그린다 (seed 0).

`analyze2.py` 는 에피소드당 숫자 하나(최대 점수)로 줄여 AUROC 를 낸다. 그 숫자가 어디서 나오는지는
궤적을 봐야 안다. 여기서 확인하는 것 셋:

  1. 점수가 **시간에 따라 어떻게 변하는가** -- SAFE-MLP 는 sigmoid 를 누적합하므로 구조적으로 단조
     증가한다 (indep.py:62). Head T 는 호출마다 독립이라 올라갔다 내려올 수 있다. 그 차이가
     Test-Time Recovery 트리거에서 갈린다.
  2. 성공 궤적과 실패 궤적이 **언제** 갈라지는가. 경보선(val_seen 성공 에피소드에서 잡은 5% 오경보
     임계값)을 같이 그려서, 그 선을 넘는 시점이 곧 탐지 시점이 되게 한다.
  3. 같은 과제 안에서 보는 것이므로 "어느 과제가 어려운가"는 기여할 수 없다.

임계값은 분석과 같은 통계량이다 -- val_seen 의 **성공** 에피소드 최대 점수의 95 분위수.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SAFE_ROOT = Path.home() / "yuna/_ext/safe_official"
X = Path.home() / "yuna/xattn_detector"
for p in (HERE, SAFE_ROOT, X, X.parent / "safe_detector"):
    sys.path.insert(0, str(p))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import wandb  # noqa: E402

import rollouts2 as R2  # noqa: E402
import run as RUN  # noqa: E402
import run2 as RUN2  # noqa: E402
from analyze import clock_scores, head_T_scores  # noqa: E402

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

EXEC = 10
FAR = 0.05
MODEL = {"SAFE-MLP": "indep", "SAFE-LSTM": "lstm"}
ORDER = ("SAFE-MLP", "SAFE-LSTM", "SAFE-MLP (Mean/Mean)", "SAFE-LSTM (Mean/Mean)",
         "Head T (suf_mean)", "Head T (같은 칸)", "clock (시계)")
C_FAIL, C_OK = "#c0392b", "#2471a3"


def far_threshold(splits, scores, far=FAR):
    m = [s[: len(r.hidden_states)].max() for r, s in zip(splits["val_seen"], scores["val_seen"])
         if r.episode_success]
    return float(np.quantile(m, 1.0 - far))


def median_curve(curves, n):
    """호출 index k 에서 아직 살아 있는 에피소드들의 중앙값. 짧은 에피소드는 그 index 에 없을 뿐이다."""
    out = np.full(n, np.nan)
    for k in range(n):
        v = [c[k] for c in curves if len(c) > k]
        if len(v) >= 3:
            out[k] = float(np.median(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(HERE / "results2"))
    ap.add_argument("--out", default=str(HERE / "figures"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    wandb.init(mode="disabled")
    res_dir, out = Path(args.res), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 선택 (analyze2 와 같은 규칙)
    df = pd.DataFrame([json.loads(l) for l in open(res_dir / "grid.jsonl") if l.strip()])
    chosen = {}
    for label, model in MODEL.items():
        g = (df[df.model == model].groupby(["agg_hori", "agg_diff", "lr", "reg"])
             .early_seen.mean().reset_index())
        b = g.loc[g.early_seen.idxmax()]
        chosen[label] = (b.agg_hori, b.agg_diff, float(b.lr), float(b.reg))
    dm = pd.DataFrame([json.loads(l) for l in open(res_dir / "grid_mean.jsonl") if l.strip()])
    for label, model in list(MODEL.items()):
        g = dm[dm.model == model].groupby(["lr", "reg"]).early_seen.mean().reset_index()
        b = g.loc[g.early_seen.idxmax()]
        chosen[f"{label} (Mean/Mean)"] = ("Mean", "Mean", float(b.lr), float(b.reg))
        MODEL[f"{label} (Mean/Mean)"] = model
    for k, (h, d, lr, reg) in chosen.items():
        print(f"  {k:24s} {h}/{d}  lr={lr:<8g} λ_reg={reg:<7g}", flush=True)

    cache = {}

    def get(cell):
        if cell not in cache:
            cache[cell] = R2.load_rollouts(RUN2.DATA_A, cell[0], cell[1], verbose=False)
        return cache[cell]

    # ---------------------------------------------------------------- 학습 + 점수
    curves, thr, splits_ref = {}, {}, None
    for label, (h, d, lr, reg) in chosen.items():
        rs, id2g = get((h, d))
        _, splits, sc, _, _ = RUN.run_once(rs, id2g, MODEL[label], lr, reg, args.seed, None, args.device)
        curves[label], thr[label] = (splits, sc), far_threshold(splits, sc)
        print(f"  {label:24s} 학습 끝, 5% 임계값 {thr[label]:+.4f}", flush=True)
        if label == "SAFE-LSTM":
            splits_ref, id2g_ref = splits, id2g
            for nm, s in (("Head T (같은 칸)", head_T_scores(splits, args.seed)),
                          ("clock (시계)", clock_scores(splits))):
                curves[nm], thr[nm] = (splits, s), far_threshold(splits, s)
                print(f"  {nm:24s} 학습 끝, 5% 임계값 {thr[nm]:+.4f}", flush=True)
            rsm, _ = get(("Mean", "Mean"))
            by_id = {(r.task_id, r.episode_idx): r for r in rsm}
            sp_m = {k: [by_id[(r.task_id, r.episode_idx)] for r in v] for k, v in splits.items()}
            s = head_T_scores(sp_m, args.seed)
            curves["Head T (suf_mean)"], thr["Head T (suf_mean)"] = (sp_m, s), far_threshold(sp_m, s)
            print(f"  {'Head T (suf_mean)':24s} 학습 끝, 5% 임계값 {thr['Head T (suf_mean)']:+.4f}",
                  flush=True)

    groups = sorted({id2g_ref[r.task_id] for r in splits_ref["val_unseen"]})
    print(f"\n홀드아웃 과제 {groups}\n", flush=True)

    # ---------------------------------------------------------------- 긴 형식 저장
    rows = []
    for label in ORDER:
        sp, sc = curves[label]
        for r, s in zip(sp["val_unseen"], sc["val_unseen"]):
            s = np.asarray(s)[: len(r.hidden_states)]
            for k, v in enumerate(s):
                rows.append(dict(detector=label, task=id2g_ref[r.task_id], init=r.episode_idx,
                                 success=int(r.episode_success), call=k, env_step=k * EXEC,
                                 score=float(v), thr=thr[label]))
    long = pd.DataFrame(rows)
    long.to_csv(out / "curves_val_unseen.csv.gz", index=False, compression="gzip")

    # 정규화 상수: 0 = 경보선, -1 = val_seen 성공의 전형적 수준. 그림 2 와 영상이 같은 축을 쓰도록 남긴다.
    norm = {}
    for label in ORDER:
        sp, sc = curves[label]
        lo = float(np.median(np.concatenate([np.asarray(x)[: len(q.hidden_states)]
                                             for q, x in zip(sp["val_seen"], sc["val_seen"])
                                             if q.episode_success])))
        sl = thr[label] - lo
        norm[label] = dict(thr=thr[label], lo=lo, scale=sl if abs(sl) > 1e-9 else 1.0)
    (out / "curves_norm.json").write_text(json.dumps(norm, indent=2, ensure_ascii=False))
    print(f"궤적 {len(long):,} 행 -> {out/'curves_val_unseen.csv.gz'}", flush=True)

    # ---------------------------------------------------------------- 그림 1: 탐지기 x 과제
    nr, nc = len(ORDER), len(groups)
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.3 * nr), sharex=True)
    for i, label in enumerate(ORDER):
        sp, sc = curves[label]
        for j, g in enumerate(groups):
            ax = axes[i, j]
            sel = [(r, np.asarray(s)[: len(r.hidden_states)])
                   for r, s in zip(sp["val_unseen"], sc["val_unseen"]) if id2g_ref[r.task_id] == g]
            n_max = max(len(s) for _, s in sel)
            for r, s in sel:
                ax.plot(np.arange(len(s)) * EXEC, s, lw=0.5, alpha=0.22,
                        color=C_OK if r.episode_success else C_FAIL)
            for ok, col in ((1, C_OK), (0, C_FAIL)):
                cs = [s for r, s in sel if r.episode_success == ok]
                if cs:
                    ax.plot(np.arange(n_max) * EXEC, median_curve(cs, n_max), lw=2.0, color=col)
            ax.axhline(thr[label], color="k", ls="--", lw=1.0)
            ax.margins(x=0.01)
            if i == 0:
                nf = sum(1 for r, _ in sel if not r.episode_success)
                ax.set_title(f"{g}\n실패 {nf}/{len(sel)}", fontsize=9)
            if j == 0:
                ax.set_ylabel(label, fontsize=8)
            if i == nr - 1:
                ax.set_xlabel("환경 스텝", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle(f"val_unseen 실패 점수 궤적 (seed {args.seed}) — 빨강 실패 / 파랑 성공, "
                 f"굵은 선 중앙값, 점선 = val_seen 성공에서 잡은 {FAR:.0%} 오경보 임계값", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "curves_by_task.png", dpi=140)
    plt.close(fig)
    print(f"-> {out/'curves_by_task.png'}", flush=True)

    # ---------------------------------------------------------------- 그림 2: 같은 에피소드, 탐지기 겹쳐 보기
    pick = ("SAFE-MLP", "SAFE-LSTM", "Head T (suf_mean)", "clock (시계)")
    styles = dict(zip(pick, ("-", "-", "-", ":")))
    cols = dict(zip(pick, ("#c0392b", "#e67e22", "#1f8a4c", "#7f8c8d")))
    # 과제마다 실패 1 + 성공 1, 가장 긴 것부터
    eps = []
    for g in groups:
        for ok in (0, 1):
            cand = [r for r in splits_ref["val_unseen"]
                    if id2g_ref[r.task_id] == g and r.episode_success == ok]
            if cand:
                cand.sort(key=lambda r: len(r.hidden_states))
                eps.append(cand[len(cand) // 2])      # 중앙 길이 -- 가장 긴 성공은 실패처럼 보인다
    fig, axes = plt.subplots(len(groups), 2, figsize=(11, 2.4 * len(groups)), squeeze=False)
    for n, r0 in enumerate(eps):
        ax = axes[n // 2, n % 2]
        for label in pick:
            sp, sc = curves[label]
            idx = next(i for i, r in enumerate(sp["val_unseen"])
                       if r.task_id == r0.task_id and r.episode_idx == r0.episode_idx)
            s = np.asarray(sc["val_unseen"][idx])[: len(r0.hidden_states)]
            lo = np.median(np.concatenate([np.asarray(x)[: len(q.hidden_states)]
                                           for q, x in zip(sp["val_seen"], sc["val_seen"])
                                           if q.episode_success]))
            scale = thr[label] - lo
            scale = scale if abs(scale) > 1e-9 else 1.0
            ax.plot(np.arange(len(s)) * EXEC, (s - thr[label]) / scale, lw=1.6,
                    ls=styles[label], color=cols[label], label=label)
        ax.axhline(0.0, color="k", ls="--", lw=1.0)
        ax.set_title(f"{id2g_ref[r0.task_id]} init {r0.episode_idx} — "
                     f"{'성공' if r0.episode_success else '실패'} "
                     f"({len(r0.hidden_states)*EXEC} 스텝)", fontsize=9)
        ax.set_xlabel("환경 스텝", fontsize=8)
        ax.set_ylabel("정규화 점수", fontsize=8)
        ax.tick_params(labelsize=7)
        if n == 0:
            ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("같은 롤아웃을 탐지기별로 - 0 = 5% 오경보 경보선, -1 = val_seen 성공의 전형적 수준",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out / "curves_examples.png", dpi=140)
    plt.close(fig)
    print(f"-> {out/'curves_examples.png'}", flush=True)

    # ---------------------------------------------------------------- 표: 경보선을 언제 넘는가
    print("=== 과제별, 5% 오경보 임계값을 처음 넘는 환경 스텝 (실패 에피소드만) ===")
    print(f"  {'탐지기':<22s} {'과제':<20s} {'탐지율':>7s} {'중앙 탐지 스텝':>14s} {'중앙 리드타임':>13s}")
    tab = []
    for label in ORDER:
        sp, sc = curves[label]
        for g in groups:
            det, lead, n = [], [], 0
            for r, s in zip(sp["val_unseen"], sc["val_unseen"]):
                if id2g_ref[r.task_id] != g or r.episode_success:
                    continue
                n += 1
                s = np.asarray(s)[: len(r.hidden_states)]
                hit = np.nonzero(s >= thr[label])[0]
                if len(hit):
                    det.append(int(hit[0]) * EXEC)
                    lead.append((len(s) - int(hit[0])) * EXEC)
            row = dict(detector=label, task=g, n_fail=n, det_rate=len(det) / max(n, 1),
                       med_det_step=float(np.median(det)) if det else np.nan,
                       med_lead=float(np.median(lead)) if lead else np.nan)
            tab.append(row)
            print(f"  {label:<22s} {g:<20s} {row['det_rate']:7.2f} "
                  f"{row['med_det_step']:14.0f} {row['med_lead']:13.0f}")
        print()
    pd.DataFrame(tab).to_csv(out / "curves_detect_time.csv", index=False)

    # ------------------------------------------------------------ 임계값이 과제를 넘어가는가
    print("=== 임계값 이전(transfer) 문제: 전역 임계값 vs 과제별 임계값 ===")
    print("  과제별 임계값은 **해당 홀드아웃 과제의 성공 에피소드**를 봐야 잡을 수 있다. 실전 수치가")
    print("  아니라, 순위(AUROC)는 살아 있는데 고정 임계값만 안 맞는지 보려고 둔 참고선이다.\n")
    print(f"  {'탐지기':<22s} {'과제':<20s} {'전역 탐지율':>11s} {'과제별 탐지율':>13s} "
          f"{'과제별 중앙 리드':>16s}")
    tab2 = []
    for label in ORDER:
        sp, sc = curves[label]
        for g in groups:
            ep = [(r, np.asarray(s)[: len(r.hidden_states)])
                  for r, s in zip(sp["val_unseen"], sc["val_unseen"]) if id2g_ref[r.task_id] == g]
            ok = [s.max() for r, s in ep if r.episode_success]
            fails = [(r, s) for r, s in ep if not r.episode_success]
            tg = float(np.quantile(ok, 1.0 - FAR)) if ok else np.nan
            d_glob = np.mean([bool((s >= thr[label]).any()) for _, s in fails]) if fails else np.nan
            hits = [np.nonzero(s >= tg)[0] for _, s in fails]
            d_task = np.mean([len(h) > 0 for h in hits]) if fails else np.nan
            lead = [(len(s) - int(h[0])) * EXEC for (_, s), h in zip(fails, hits) if len(h)]
            med = float(np.median(lead)) if lead else np.nan
            tab2.append(dict(detector=label, task=g, thr_global=thr[label], thr_task=tg,
                             det_global=d_glob, det_task=d_task, med_lead_task=med))
            print(f"  {label:<22s} {g:<20s} {d_glob:11.2f} {d_task:13.2f} {med:16.0f}")
        print()
    pd.DataFrame(tab2).to_csv(out / "curves_threshold_transfer.csv", index=False)


if __name__ == "__main__":
    main()
