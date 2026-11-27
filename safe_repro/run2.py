"""SAFE 재현 2단계 -- 공식 pi0 스윕을 그대로. 집계 9칸 전부, 행동 기반 베이스라인 포함.

1단계(`run.py`)와 다른 점은 데이터뿐이다. 모델·손실·분할·지표는 똑같이 공식 구현을 그대로 import 한다.

    1단계   agg_diff = Mean 고정 (수집 때 평균해 버림)   공식 9칸 중 0칸
    2단계   agg_hori x agg_diff = {First, Last, First&Last}^2   공식 9칸 전부

새로 가능해진 것: `rnd` (행동 청크를 UNet 으로 예측), `stac_single` (세트 A), 그리고 다중 샘플 손수지표
13종 (세트 B). 공식 `scripts/batch_training/submit_pi0diff_libero.bash` 의 다섯 블록을 그대로 옮긴 것이
아래 네 모드다.

    --grid          lstm/indep x lr 5 x reg 3 x seed 3 x 9칸     (공식 7-33행)
    --baselines     embed 32설정 + logpZO + rnd x seed 3 x 9칸   (공식 35-121행)
    --handcrafted   세트 A/B 의 사전계산 지표                    (공식 123-142행)

    conda activate fasi
    python safe_repro/run2.py --smoke
    python safe_repro/run2.py --grid --out results2
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SAFE_ROOT = Path.home() / "yuna/_ext/safe_official"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SAFE_ROOT))

import wandb  # noqa: E402

import rollouts2 as R2  # noqa: E402
from run import MODEL_CFG, headline, make_cfg, run_once, LRS, REGS, SEEDS  # noqa: E402
from failure_prob.conf import RNDModelConfig  # noqa: E402
from failure_prob.data.utils import split_rollouts_by_seen_unseen  # noqa: E402
from failure_prob.utils.metrics import eval_scores_roc_prc  # noqa: E402
from failure_prob.utils.random import seed_everything  # noqa: E402

MODEL_CFG.setdefault("rnd", RNDModelConfig)

DATA_A = HERE / "data/stage2_A"
DATA_B = HERE / "data/stage2_B"
OFFICIAL = R2.OFFICIAL_AGGS                      # ("First", "Last", "First&Last")
CELLS = [(h, d) for h in OFFICIAL for d in OFFICIAL]   # 공식 9칸

# 공식 스크립트의 베이스라인 격자. 1단계와 같되 `rnd` 가 더해졌다 -- 행동 벡터가 생겼기 때문이다.
BASELINES = (
    [dict(model="embed", distance=d, topk=k, cumsum=c)
     for d in ("cosine", "euclid") for k in (1, 5, 10) for c in (False, True)]
    + [dict(model="embed", distance="mahala", cumsum=c) for c in (False, True)]
    + [dict(model="embed", distance="pca_kmeans", pca_dim=p, n_clusters=n, cumsum=c)
       for p in (32, 64, 128) for n in (16, 32, 64) for c in (False, True)]
    + [dict(model="logpZO", batch_size=32, forward_chunk_size=512)]
    + [dict(model="rnd", batch_size=32)]
)


def cell_tag(h, d):
    return f"{h}/{d}"


def handcrafted(root, out_path, device="cuda"):
    """세트의 사전계산 지표를 학습 탐지기와 같은 지표로 평가한다 (공식 log_precomputed_only 경로)."""
    rs, id2g = R2.load_rollouts(root, "First", "First", logs=True)
    seen, unseen = R2.seen_unseen_ids(id2g)
    cols = list(rs[0].logs.columns)
    print(f"  지표 {len(cols)}열: {', '.join(cols)}", flush=True)
    for seed in SEEDS:
        seed_everything(seed)
        dim = rs[0].hidden_states.shape[-1]
        cfg = make_cfg("indep", None, None, 1, dim, device_cuda=False)
        splits = split_rollouts_by_seen_unseen(cfg, rs, seen, unseen)
        for col in cols:
            scores = {k: [r.logs[col].values.astype(np.float64) for r in v] for k, v in splits.items()}
            logged = eval_scores_roc_prc(splits, scores, "model", time_quantiles=[1.0],
                                         plot_auc_curves=False, plot_score_curves=False)
            e_s, f_s = headline(logged, "val_seen")
            e_u, f_u = headline(logged, "val_unseen")
            row = dict(model="handcrafted", spec=col, seed=seed, set=Path(root).name,
                       early_seen=e_s, end_seen=f_s, early_unseen=e_u, end_unseen=f_u,
                       early_seen_task=logged.get("falert_early_roc_auc_taskwise/model_val_seen"),
                       early_unseen_task=logged.get("falert_early_roc_auc_taskwise/model_val_unseen"),
                       end_unseen_task=logged.get("falert_end_roc_auc_taskwise/model_val_unseen"))
            print(json.dumps(row), flush=True)
            with open(out_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--handcrafted", action="store_true")
    ap.add_argument("--only-model", default="", help="--baselines 를 한 모델로 좁힌다 (embed/logpZO/rnd)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(HERE / "results2"))
    args = ap.parse_args()
    wandb.init(mode="disabled")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        print("=== 배선 확인: 9칸 적재 + LSTM 1칸 + rnd 1칸 ===")
        for h, d in CELLS:
            rs, id2g = R2.load_rollouts(DATA_A, h, d, verbose=False)
            print(f"  {cell_tag(h,d):24s} {len(rs):4d} 롤아웃 특징 {rs[0].hidden_states.shape[-1]:5d}차원 "
                  f"행동 {tuple(rs[0].action_vectors.shape)}", flush=True)
        rs, id2g = R2.load_rollouts(DATA_A, "First", "First")
        for name, kw, ep in (("lstm", {}, args.epochs or 50), ("rnd", dict(batch_size=32), 5)):
            t0 = time.time()
            _, splits, _, logged, _ = run_once(rs, id2g, name, None if name == "rnd" else 3e-4,
                                               None if name == "rnd" else 1e-2, 0, ep, args.device, **kw)
            e, f = headline(logged, "val_unseen")
            print(f"  {name:6s} {ep} epoch  val_unseen early {e:.4f} end {f:.4f}  ({time.time()-t0:.1f}s)")
        for k, v in splits.items():
            print(f"  {k:11s} {len(v):4d} 롤아웃  성공 {sum(r.episode_success for r in v):3d}")
        return

    if args.grid:
        path = out_dir / "grid.jsonl"
        for h, d in CELLS:
            rs, id2g = R2.load_rollouts(DATA_A, h, d)
            for model_name, lr, reg, seed in itertools.product(("indep", "lstm"), LRS, REGS, SEEDS):
                t0 = time.time()
                _, splits, _, logged, _ = run_once(rs, id2g, model_name, lr, reg, seed,
                                                   args.epochs or 1000, args.device)
                row = dict(agg_hori=h, agg_diff=d, model=model_name, lr=lr, reg=reg, seed=seed,
                           early_seen=headline(logged, "val_seen")[0],
                           end_seen=headline(logged, "val_seen")[1],
                           early_unseen=headline(logged, "val_unseen")[0],
                           end_unseen=headline(logged, "val_unseen")[1],
                           early_seen_task=logged.get("falert_early_roc_auc_taskwise/model_val_seen"),
                           early_unseen_task=logged.get("falert_early_roc_auc_taskwise/model_val_unseen"),
                           end_unseen_task=logged.get("falert_end_roc_auc_taskwise/model_val_unseen"),
                           sec=time.time() - t0)
                print(json.dumps(row), flush=True)
                with open(path, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
            del rs
        return

    if args.baselines:
        path = out_dir / "grid_baselines.jsonl"
        specs = [s for s in BASELINES if not args.only_model or s["model"] == args.only_model]
        for h, d in CELLS:
            rs, id2g = R2.load_rollouts(DATA_A, h, d)
            for spec in specs:
                spec = dict(spec)
                name = spec.pop("model")
                tag = "-".join(f"{k}={v}" for k, v in spec.items())
                for seed in SEEDS:
                    t0 = time.time()
                    try:
                        _, splits, _, logged, _ = run_once(rs, id2g, name, None, None, seed,
                                                           args.epochs, args.device, **spec)
                    except Exception as e:
                        print(json.dumps(dict(agg_hori=h, agg_diff=d, model=name, spec=tag,
                                              seed=seed, error=str(e)[:200])), flush=True)
                        continue
                    row = dict(agg_hori=h, agg_diff=d, model=name, spec=tag, seed=seed,
                               early_seen=headline(logged, "val_seen")[0],
                               end_seen=headline(logged, "val_seen")[1],
                               early_unseen=headline(logged, "val_unseen")[0],
                               end_unseen=headline(logged, "val_unseen")[1],
                               early_seen_task=logged.get("falert_early_roc_auc_taskwise/model_val_seen"),
                               early_unseen_task=logged.get("falert_early_roc_auc_taskwise/model_val_unseen"),
                               end_unseen_task=logged.get("falert_end_roc_auc_taskwise/model_val_unseen"),
                               sec=time.time() - t0)
                    print(json.dumps(row), flush=True)
                    with open(path, "a") as fh:
                        fh.write(json.dumps(row) + "\n")
            del rs
        return

    if args.handcrafted:
        path = out_dir / "handcrafted.jsonl"
        for root in (DATA_A, DATA_B):
            if not (Path(root) / "episodes.jsonl").exists():
                print(f"  건너뜀 (없음): {root}")
                continue
            print(f"=== {Path(root).name} ===", flush=True)
            handcrafted(root, path, args.device)
        return

    ap.error("--smoke / --grid / --baselines / --handcrafted 중 하나를 고르세요")


if __name__ == "__main__":
    main()
