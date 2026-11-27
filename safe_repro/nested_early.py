"""중첩 교차검증: '설정 탐색' 이라는 절차 자체가 기존 설정보다 나은가.

왜 이게 필요한가. 앞선 두 선택 규율이 모두 실패했다.
  val_seen 으로 고르기        -> val_unseen 과 역상관 (wd=1.0 이 seen 1위, unseen 꼴찌)
  학습과제 4겹 CV 로 고르기    -> 역시 역상관 (cv_macro vs unseen pre_macro, Pearson -0.419)
두 경우 모두 '고정된 홀드아웃 4과제' 하나로만 검증했다. 그 4개가 특이한 것인지, 아니면 애초에 이
데이터에서 과제 전이를 예측할 수 없는 것인지 구분이 안 된다.

그래서 홀드아웃을 고정하지 않는다. 바깥 루프에서 20개 과제 중 4개를 무작위로 빼고, 안쪽 루프는 남은
16개 '안에서만' 설정을 고른 뒤, 그 설정을 빠진 4개에서 한 번 평가한다. 바깥 홀드아웃은 선택에 전혀
쓰이지 않으므로, 나오는 숫자는 '탐색+학습' 이라는 절차 전체의 불편추정값이다.

팔 셋을 같은 바깥 홀드아웃에서 비교한다.
    selected  안쪽 CV 로 고른 설정        <- 탐색이 도움이 되는가
    baseline  기존 Head T 설정 고정        <- 안 고르고 그냥 쓰면
    oracle    바깥 홀드아웃에서의 최고      <- 진단용 상한. 선택에 쓰지 않는다

    conda activate fasi
    python safe_repro/nested_early.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"):
    sys.path.insert(0, str(p))

import rollouts2 as R2  # noqa: E402
from improve_early import evaluate, features, labels_weights, pre_auroc, train_on  # noqa: E402

DATA = HERE / "data/stage2_A"
CELLS = [("Mean", "Mean"), ("Last", "Last"), ("Last", "First&Last")]
BASE = dict(cell=("Mean", "Mean"), scheme="all", wd=1.0, ctx="none", head="linear")
CANDS = [dict(cell=c, scheme=s, wd=1.0, ctx=x, head="linear")
         for c in CELLS for s in ("all", "pre") for x in ("none", "delta", "win3")]


def load_all():
    """칸마다 한 번만 읽고, 이후 분할은 task_id 필터로만 한다."""
    store, onset = {}, None
    for cell in CELLS:
        rs, id2g = R2.load_rollouts(DATA, cell[0], cell[1], verbose=False)
        store[cell] = rs
        if onset is None:
            g2id = {v: k for k, v in id2g.items()}
            onset = {}
            for line in (DATA / "episodes.jsonl").read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                o = [v for v in r["condition_onset_step"].values() if v is not None]
                if o:
                    onset[(g2id[f"{r['suite']}/t{r['task']}"], r["init"])] = min(o) // 10
    tasks = sorted({r.task_id for r in next(iter(store.values()))})
    return store, onset, tasks


def fit_eval(store, onset, cfg, train_tasks, test_tasks, seed, device):
    rs = store[cfg["cell"]]
    tr = [r for r in rs if r.task_id in train_tasks]
    te = [r for r in rs if r.task_id in test_tasks]
    net, mu, sd = train_on(tr, onset, cfg["scheme"], cfg["wd"], cfg["ctx"],
                           cfg["head"], seed, device)
    return evaluate(net, mu, sd, te, onset, cfg["ctx"], device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(HERE / "results_early"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    store, onset, tasks = load_all()
    print(f"과제 {len(tasks)}개, 후보 설정 {len(CANDS)}개, 바깥 반복 {args.repeats}회", flush=True)
    rows = []
    for rep in range(args.repeats):
        rng = np.random.default_rng(1000 + rep)
        hold = set(rng.choice(tasks, 4, replace=False).tolist())
        inner = [t for t in tasks if t not in hold]
        order = rng.permutation(inner)
        folds = [set(order[i::4].tolist()) for i in range(4)]
        t0 = time.time()

        # --- 안쪽: 남은 16개 과제 안에서만 고른다
        inner_score = []
        for cfg in CANDS:
            sc = [fit_eval(store, onset, cfg, [t for t in inner if t not in f], f,
                           args.seed, args.device)["pre_macro"] for f in folds]
            inner_score.append(np.nanmean(sc))
        best = CANDS[int(np.nanargmax(inner_score))]

        # --- 바깥: 선택에 쓰이지 않은 4과제에서 한 번
        sel = fit_eval(store, onset, best, inner, hold, args.seed, args.device)
        bas = fit_eval(store, onset, BASE, inner, hold, args.seed, args.device)
        outer_all = [fit_eval(store, onset, c, inner, hold, args.seed, args.device)["pre_macro"]
                     for c in CANDS]
        rows.append(dict(rep=rep, hold=sorted(hold),
                         selected=sel["pre_macro"], selected_full=sel["full"],
                         baseline=bas["pre_macro"], baseline_full=bas["full"],
                         oracle=float(np.nanmax(outer_all)),
                         inner_best=float(np.nanmax(inner_score)),
                         cfg=f"{best['cell'][0]}/{best['cell'][1]}-{best['scheme']}-{best['ctx']}"))
        print(f"  [{rep + 1}/{args.repeats}] hold={sorted(hold)}  고른설정 {rows[-1]['cfg']:28s} "
              f"선택 {sel['pre_macro']:.3f}  기존 {bas['pre_macro']:.3f}  상한 {rows[-1]['oracle']:.3f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "nested.csv", index=False)
    print("\n=== 바깥 홀드아웃 평균 ± 표준편차 (무작위 4과제 × "
          f"{args.repeats}회) ===")
    for c in ("selected", "baseline", "oracle"):
        print(f"  {c:10s} pre_macro {df[c].mean():.4f} ± {df[c].std():.4f}")
    d = df.selected - df.baseline
    print(f"\n  탐색 - 기존 차이 : {d.mean():+.4f} ± {d.std():.4f}   "
          f"탐색이 이긴 횟수 {int((d > 0).sum())}/{len(d)}")
    print(f"  안쪽 CV 점수 vs 바깥 실제 : Pearson {df.inner_best.corr(df.selected):+.3f}")
    print(f"\n  선택된 설정 분포:\n{df.cfg.value_counts().to_string()}")


if __name__ == "__main__":
    main()
