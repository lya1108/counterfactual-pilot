"""2단계 결과 -- SAFE 공식 탐지기(MLP/LSTM)를 집계 9칸 전부에서 비교하고, Head T 와 같은 조건에서 맞붙인다.

이번 실험의 목적은 SAFE 논문 전체 재현이 아니라 **공정한 Failure Detection 베이스라인 확보**다. 그래서
RND / embed / logpZO / STAC / 행동 분산 계열은 제외했고, 세트 B(다중 행동 샘플)도 수집하지 않았다.
남은 것은 SAFE 의 학습 탐지기 둘뿐이고, 그 둘은 공식 구현 그대로다.

보고하는 것 셋:

  1. Task Failure AUROC   에피소드별 최대 점수의 AUROC. `falert_early` 는 과제별 최소 길이까지만 보므로
                          길이 누출이 없고, `falert_end` 는 전체 길이라 길이를 같이 잰다. pooled 와
                          task-macro 를 따로 적는다 -- 홀드아웃 네 과제의 실패율이 달라 pooled 는
                          "어느 과제가 어려운지"를 아는 것만으로도 올라간다.
  2. 조기 경보            공식 Functional CP (시간에 따라 변하는 경보선) 와 split CP (고정 임계값) 의
                          평균 탐지 시간. 절대 리드타임(환경 스텝)은 우리가 따로 센다.
  3. 성공 에피소드 오경보율  공식 CP 표의 `fpr`. 음성 = 성공 에피소드이므로 그대로 오경보율이다.

선택 규칙은 공식 `scripts/get_wandb_metrics.py:199,343` 그대로 -- **val_seen 의 pooled
`falert_early_roc_auc`** (seed 평균) argmax. val_unseen 은 고른 뒤에만 본다.

Head T 는 두 줄로 적는다. `suf_mean`(= Mean/Mean) 은 Head T 가 원래 쓰는 특징이고, 선택된 칸 위의
Head T 는 특징을 같게 맞춰 **탐지기만** 비교한 것이다.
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

import wandb  # noqa: E402

import rollouts2 as R2  # noqa: E402
import run as RUN  # noqa: E402
import run2 as RUN2  # noqa: E402
from analyze import clock_scores, head_T_scores  # noqa: E402
from failure_prob.utils.metrics import (eval_functional_conformal, eval_scores_roc_prc,  # noqa: E402
                                        eval_split_conformal)

SEEDS = (0, 1, 2)
MODEL = {"SAFE-MLP": "indep", "SAFE-LSTM": "lstm"}
ORDER = ("SAFE-MLP", "SAFE-LSTM", "SAFE-MLP (Mean/Mean)", "SAFE-LSTM (Mean/Mean)",
         "Head T (suf_mean)", "Head T (같은 칸)", "clock (시계)")
EXEC = 10          # 호출 하나가 환경 10 스텝을 실행한다
FAR_TARGETS = (0.05, 0.10, 0.20)


def fname(label):
    """표 이름을 파일명으로. 'SAFE-MLP (Mean/Mean)' 의 슬래시가 디렉터리로 읽히는 것을 막는다."""
    for a, b in ((" ", "_"), ("(", ""), (")", ""), ("/", "-")):
        label = label.replace(a, b)
    return label


def W(s, w):
    """한글은 터미널에서 두 칸을 쓰지만 len() 은 1 로 센다. 그 차이를 메워 표를 맞춘다."""
    wide = sum(1 for c in str(s) if ord(c) > 0x1100)
    return str(s) + " " * max(0, w - len(str(s)) - wide)


def auroc(splits, scores, name):
    lg = eval_scores_roc_prc(splits, scores, name, time_quantiles=[1.0],
                             plot_auc_curves=False, plot_score_curves=False)
    return dict(early_pooled=lg.get(f"falert_early_roc_auc/{name}_val_unseen", np.nan),
                early_macro=lg.get(f"falert_early_roc_auc_taskwise/{name}_val_unseen", np.nan),
                end_pooled=lg.get(f"falert_end_roc_auc/{name}_val_unseen", np.nan),
                end_macro=lg.get(f"falert_end_roc_auc_taskwise/{name}_val_unseen", np.nan),
                seen_pooled=lg.get(f"falert_early_roc_auc/{name}_val_seen", np.nan))


def lead_times(splits, scores, thresh):
    """우리 코드. 고정 임계값에서 실패 에피소드의 절대 탐지 시점과 남은 환경 스텝.

    호출 i 에서 처음 임계값을 넘으면 환경 스텝 i*EXEC 에 경보가 울린다. 에피소드가 끝날 때까지 남은
    스텝은 (T - i) * EXEC 이고, 그것이 Recovery 에 쓸 수 있는 시간이다.
    """
    det_step, lead, n_det, n_fail = [], [], 0, 0
    for r, s in zip(splits["val_unseen"], scores["val_unseen"]):
        if r.episode_success:
            continue
        n_fail += 1
        hit = np.nonzero(s >= thresh)[0]
        if len(hit) == 0:
            continue
        n_det += 1
        det_step.append(int(hit[0]) * EXEC)
        lead.append((len(s) - int(hit[0])) * EXEC)
    return dict(det_rate=n_det / max(n_fail, 1),
                det_step=float(np.mean(det_step)) if det_step else np.nan,
                lead=float(np.mean(lead)) if lead else np.nan)


def far_threshold(splits, scores, far):
    """val_seen 의 **성공** 에피소드 최대 점수에서 (1-far) 분위수. 공식 split CP 의 'calib on neg' 과 같은 통계량."""
    m = [s[: len(r.hidden_states)].max() for r, s in zip(splits["val_seen"], scores["val_seen"])
         if r.episode_success]
    return float(np.quantile(m, 1.0 - far))


def far_on_success(splits, scores, thresh):
    m = [s[: len(r.hidden_states)].max() for r, s in zip(splits["val_unseen"], scores["val_unseen"])
         if r.episode_success]
    return float(np.mean(np.asarray(m) >= thresh)) if m else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(HERE / "results2"))
    ap.add_argument("--out", default=str(HERE / "results2"))
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    wandb.init(mode="disabled")
    res_dir, out = Path(args.res), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([json.loads(l) for l in open(res_dir / "grid.jsonl") if l.strip()])
    print(f"격자 {len(df)} 칸 = {df.agg_hori.nunique()}x{df.agg_diff.nunique()} 집계 x "
          f"{df.lr.nunique()} lr x {df.reg.nunique()} reg x {df.seed.nunique()} seed x "
          f"{df.model.nunique()} 모델\n")

    # ---------------------------------------------------------------- 1. 집계 9칸
    print("=== 1. 집계 9칸 비교 (각 칸의 lr/reg 는 val_seen 으로만 고름, seed 3개 평균) ===")
    print(f"  {'모델':>10s} {'agg_hori':>11s} {'agg_diff':>11s} {'차원':>6s} "
          f"{'val_seen':>9s} {'val_unseen':>11s} {'task-macro':>11s}")
    cell_rows = []
    for label, model in MODEL.items():
        g = (df[df.model == model].groupby(["agg_hori", "agg_diff", "lr", "reg"])
             [["early_seen", "early_unseen", "early_unseen_task"]].mean().reset_index())
        for (h, d), sub in g.groupby(["agg_hori", "agg_diff"], sort=False):
            b = sub.loc[sub.early_seen.idxmax()]
            dim = {("First", "First"): 1024, ("First", "Last"): 1024, ("First", "First&Last"): 2048,
                   ("Last", "First"): 1024, ("Last", "Last"): 1024, ("Last", "First&Last"): 2048,
                   ("First&Last", "First"): 2048, ("First&Last", "Last"): 2048,
                   ("First&Last", "First&Last"): 4096}[(h, d)]
            print(f"  {label:>10s} {h:>11s} {d:>11s} {dim:6d} {b.early_seen:9.4f} "
                  f"{b.early_unseen:11.4f} {b.early_unseen_task:11.4f}")
            cell_rows.append(dict(model=label, agg_hori=h, agg_diff=d, dim=dim, lr=b.lr, reg=b.reg,
                                  val_seen=b.early_seen, val_unseen=b.early_unseen,
                                  val_unseen_task=b.early_unseen_task))
    pd.DataFrame(cell_rows).to_csv(out / "cells_9.csv", index=False)
    print()

    # ---------------------------------------------------------------- 2. 선택
    print("=== 2. 선택 (val_seen pooled falert_early argmax, 9칸 x lr x reg 전체에서) ===")
    chosen = {}
    for label, model in MODEL.items():
        g = (df[df.model == model].groupby(["agg_hori", "agg_diff", "lr", "reg"])
             .early_seen.mean().reset_index())
        b = g.loc[g.early_seen.idxmax()]
        chosen[label] = (b.agg_hori, b.agg_diff, float(b.lr), float(b.reg))
        print(f"  {label:>10s} {b.agg_hori}/{b.agg_diff}  lr={b.lr:<8g} λ_reg={b.reg:<7g}"
              f"  val_seen {b.early_seen:.4f}")

    # Mean/Mean 은 공식 pi0 스윕에 없는 칸이다. Head T 가 쓰는 특징이 정확히 이것이라, 특징을 맞춘
    # 비교를 위해 참고용으로만 더한다 (`grid_mean.jsonl`, 공식 9칸 파일과 분리).
    pm = res_dir / "grid_mean.jsonl"
    if pm.exists():
        dm = pd.DataFrame([json.loads(l) for l in open(pm) if l.strip()])
        for label, model in list(MODEL.items()):
            g = dm[dm.model == model].groupby(["lr", "reg"]).early_seen.mean().reset_index()
            b = g.loc[g.early_seen.idxmax()]
            chosen[f"{label} (Mean/Mean)"] = ("Mean", "Mean", float(b.lr), float(b.reg))
            MODEL[f"{label} (Mean/Mean)"] = model
            print(f"  {label+' (Mean/Mean)':>22s} 참고용  lr={b.lr:<8g} λ_reg={b.reg:<7g}"
                  f"  val_seen {b.early_seen:.4f}")
    print()

    # ---------------------------------------------------------------- 학습 + 점수
    rows, cp_fn, cp_sp, cache = [], {}, {}, {}

    def get(cell):
        if cell not in cache:
            cache[cell] = R2.load_rollouts(RUN2.DATA_A, cell[0], cell[1], verbose=False)
        return cache[cell]

    for label, (h, d, lr, reg) in chosen.items():
        rs, id2g = get((h, d))
        for seed in SEEDS:
            _, splits, sc, _, _ = RUN.run_once(rs, id2g, MODEL[label], lr, reg, seed, None, args.device)
            rows.append(dict(detector=label, seed=seed, cell=f"{h}/{d}", **auroc(splits, sc, label)))
            for far in FAR_TARGETS:
                th = far_threshold(splits, sc, far)
                rows[-1].update({f"far{far}_{k}": v for k, v in
                                 dict(**lead_times(splits, sc, th),
                                      far=far_on_success(splits, sc, th)).items()})
            if seed == 0:
                cp_fn[label] = pd.DataFrame(eval_functional_conformal(
                    splits, sc, label, calib_split_names=["val_seen"], test_split_names=["val_unseen"])[0])
                cp_sp[label] = pd.DataFrame(eval_split_conformal(
                    splits, sc, label, calib_split_names=["val_seen"], test_split_names=["val_unseen"]))

            if label == "SAFE-LSTM":  # 같은 split 위에 참조 탐지기   # 같은 split 객체 위에서 참조 탐지기를 얹는다
                ref = {"Head T (같은 칸)": head_T_scores(splits, seed),
                       "clock (시계)": clock_scores(splits)}
                rsm, _ = get(("Mean", "Mean"))
                by_id = {(r.task_id, r.episode_idx): r for r in rsm}
                sp_m = {k: [by_id[(r.task_id, r.episode_idx)] for r in v] for k, v in splits.items()}
                ref["Head T (suf_mean)"] = head_T_scores(sp_m, seed)
                for nm, s in ref.items():
                    sp = sp_m if nm == "Head T (suf_mean)" else splits
                    rows.append(dict(detector=nm, seed=seed,
                                     cell="Mean/Mean" if nm == "Head T (suf_mean)" else f"{h}/{d}",
                                     **auroc(sp, s, nm)))
                    for far in FAR_TARGETS:
                        th = far_threshold(sp, s, far)
                        rows[-1].update({f"far{far}_{k}": v for k, v in
                                         dict(**lead_times(sp, s, th),
                                              far=far_on_success(sp, s, th)).items()})
                    if seed == 0:
                        cp_fn[nm] = pd.DataFrame(eval_functional_conformal(
                            sp, s, nm, calib_split_names=["val_seen"], test_split_names=["val_unseen"])[0])
                        cp_sp[nm] = pd.DataFrame(eval_split_conformal(
                            sp, s, nm, calib_split_names=["val_seen"], test_split_names=["val_unseen"]))

    res = pd.DataFrame(rows)
    res.to_csv(out / "per_seed.csv", index=False)
    cells = res.groupby("detector").cell.first()
    tbl = res.drop(columns=["cell"]).groupby("detector").agg(["mean", "std"])
    order = [d for d in ORDER if d in tbl.index]

    # ---------------------------------------------------------------- 3. Task Failure AUROC
    print("=== 3. Task Failure AUROC (val_unseen, 3 seed 평균±표준편차) ===")
    print(f"  {W('탐지기',20)} {W('집계칸',14)} {'early pooled':>15s} {'early task-macro':>17s} "
          f"{'end pooled':>13s} {'end task-macro':>15s}")
    for d in order:
        r = tbl.loc[d]
        f = lambda k: f"{r[(k,'mean')]:.3f}±{r[(k,'std')]:.3f}"
        print(f"  {W(d,20)} {W(cells[d],14)} {f('early_pooled'):>15s} {f('early_macro'):>17s} "
              f"{f('end_pooled'):>13s} {f('end_macro'):>15s}")
    tbl.to_csv(out / "summary_3seed.csv")
    print()

    # ---------------------------------------------------------------- 4. 오경보율 고정 작동점
    print("=== 4. 성공 에피소드 오경보율을 맞춘 작동점 (임계값은 val_seen 성공 에피소드에서만) ===")
    print("  탐지 시점은 환경 스텝, 리드타임은 경보부터 에피소드 끝까지 남은 환경 스텝")
    for far in FAR_TARGETS:
        print(f"  --- 목표 오경보율 {far:.0%} ---")
        print(f"  {W('탐지기',20)} {'실제 오경보율':>13s} {'실패 탐지율':>12s} "
              f"{'평균 탐지 스텝':>14s} {'평균 리드타임':>13s}")
        for d in order:
            r = tbl.loc[d]
            g = lambda k: r[(f"far{far}_{k}", "mean")]
            print(f"  {W(d,20)} {g('far'):13.3f} {g('det_rate'):12.3f} "
                  f"{g('det_step'):14.0f} {g('lead'):13.0f}")
        print()

    # ---------------------------------------------------------------- 5. Functional CP
    print("=== 5. Functional CP (공식), eval_time='by earliest stop', seed 0 ===")
    for label, dd in cp_fn.items():
        sub = dd[dd["time"] == "by earliest stop"]
        a = sub[np.isclose(sub.alpha, args.alpha)]
        if len(a):
            r = a.iloc[0]
            print(f"  {W(label,20)} α={args.alpha}: 오경보율 {r.fpr:.3f} (명목 {args.alpha:.2f}), "
                  f"탐지율 {r.tpr:.3f}, 평균 상대 탐지시간 {r.avg_det_time:.3f}, bal_acc {r.bal_acc:.3f}")
        dd.to_csv(out / f"cpfunc_{fname(label)}.csv", index=False)
    print()
    for label, dd in cp_sp.items():
        dd.to_csv(out / f"cpsplit_{fname(label)}.csv", index=False)

    # ---------------------------------------------------------------- 6. 1단계 대비
    p1 = HERE / "results3/summary_3seed.csv"
    if p1.exists():
        print("=== 6. 1단계(agg_diff=Mean 고정) 대비 early task-macro ===")
        old = pd.read_csv(p1, header=[0, 1], index_col=0)
        alias = {"SAFE-MLP": "SAFE-MLP", "SAFE-LSTM": "SAFE-LSTM",
                 "Head T (suf_mean)": "Head T (ours)", "clock (시계)": "clock (시계)"}
        print(f"  {W('탐지기',20)} {'1단계':>9s} {'2단계':>9s} {'차이':>8s}")
        for d in order:
            k = alias.get(d)
            if k is None or k not in old.index:
                continue
            a = float(old.loc[k, ("early_macro", "mean")])
            b = float(tbl.loc[d, ("early_macro", "mean")])
            print(f"  {W(d,20)} {a:9.3f} {b:9.3f} {b-a:+8.3f}")
        print("  (1단계와 2단계는 롤아웃이 다르다 — 360개 중 32개가 성공/실패가 뒤집혔다)")


if __name__ == "__main__":
    main()
