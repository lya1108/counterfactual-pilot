"""2단계 데이터(`data/stage2_A`, `data/stage2_B`)를 SAFE 의 `Rollout` 으로 바꾼다.

1단계의 `rollouts.py` 는 denoise 축이 이미 평균된 `suf_tokens` 를 읽었기 때문에 `agg_diff` 가 Mean 에
고정됐다. 여기서는 `pre_velocity` (10, 50, 1024) 원본을 읽어 공식 스윕 9칸을 모두 만든다.

집계 순서는 공식 `failure_prob/data/pizero.py:74-80` 과 같다 -- horizon 축(-2)을 먼저 줄이고, 그 다음
denoise 축을 줄인다.

    (10, 50, 1024) --horizon_idx_rel--> (10, dim) --diff_idx_rel--> (dim,)

손수지표는 우리가 다시 구현하지 않는다. 공식 `compute_hand_crafted_metrics` 에 `policy_records` 모양
(`[{"actions": ...}, ...]`)으로 그대로 넘긴다. 행동 배열의 차원 수가 3이면 단일 샘플 경로(`stac_single`),
4면 다중 샘플 경로(`stac_single` + 분산 5종 + `entropy_linkage` 8종 + `stac_mmd`)가 돈다.

세트 B 는 은닉상태를 저장하지 않는다(10 GB 를 아낀다). 공식 평가 코드에서 `hidden_states` 는 길이를 재는
`len(r.hidden_states)` 외에 쓰이지 않으므로(metrics.py:215,403,458,459) 길이만 맞춘 (T, 1) 더미를 넣는다.
세트 B 는 `train.log_precomputed_only=True` 경로에만 쓰이고 학습에는 절대 쓰이지 않는다 -- 공식
`submit_pi0diff_libero.bash:135-142` 와 같다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SAFE_ROOT = Path.home() / "yuna/_ext/safe_official"
if str(SAFE_ROOT) not in sys.path:
    sys.path.insert(0, str(SAFE_ROOT))

from failure_prob.data.utils import Rollout, process_tensor_idx_rel, set_task_min_step  # noqa: E402

# `failure_prob.data.pizero_fast` 는 모듈 맨 위에서 natsort 를 import 하는데, 그건 이 파일의 디스크
# 로더(`load_rollouts_from_root`)가 pkl 경로를 정렬할 때만 쓰인다. 우리가 꺼내 쓰는
# `compute_hand_crafted_metrics` 는 natsort 를 건드리지 않는다. 공용 conda 환경(fasi)은 중범 것이라
# 패키지를 설치하지 않기로 했으므로, 이 프로세스 안에서만 보이는 더미를 끼운다.
if "natsort" not in sys.modules:
    import types
    _ns = types.ModuleType("natsort")
    _ns.natsorted = sorted
    sys.modules["natsort"] = _ns

from failure_prob.data.pizero_fast import compute_hand_crafted_metrics  # noqa: E402

from rollouts import EVAL_GROUPS, seen_unseen_ids  # noqa: E402,F401  -- 홀드아웃 4그룹 공유

# SAFE 의 agg 이름 -> `process_tensor_idx_rel` 이 받는 명령. 공식 pi0 스윕은 앞의 셋만 돈다.
AGG = {"First": 0.0, "Last": 1.0, "First&Last": "concat-2", "Mean": "mean"}
OFFICIAL_AGGS = ("First", "Last", "First&Last")
EXEC_HORIZON = 10


class _Cfg:
    """compute_hand_crafted_metrics 가 읽는 필드만 가진 최소 cfg."""

    class dataset:
        rbf_beta = 1.0  # 공식 기본값 (conf/__init__.py:37)


def _groups(root: Path) -> dict[str, int]:
    gs = set()
    for line in (root / "episodes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            gs.add(f"{r['suite']}/t{r['task']}")
    return {g: i for i, g in enumerate(sorted(gs))}


def _cache_path(root: Path, agg_hori: str, agg_diff: str) -> Path:
    tag = f"{agg_hori}_{agg_diff}".replace("&", "and")
    return root / "cache" / f"{tag}.npz"


def load_rollouts(root, agg_hori="First", agg_diff="First", logs=False, verbose=True, cache=True):
    """-> (list[Rollout], {task_id: 'suite/tN'}).  세트 A 는 특징+행동, 세트 B 는 손수지표만.

    `cache=True` 면 집계된 특징만 `cache/{hori}_{diff}.npz` 에 모아 둔다. `pre_velocity` 원본은 세트 A
    전체가 10 GB 라 칸마다 다시 읽으면 I/O 만으로 수십 분이 든다. 캐시는 에피소드 순서(episodes.jsonl)와
    호출 길이를 함께 저장하고, 둘 중 하나라도 어긋나면 버리고 다시 만든다.
    """
    root = Path(root)
    gid = _groups(root)
    ch, cd = AGG[agg_hori], AGG[agg_diff]
    names = [json.loads(l)["npz"] for l in (root / "episodes.jsonl").read_text().splitlines() if l.strip()]
    cpath = _cache_path(root, agg_hori, agg_diff)
    cached = None
    if cache and cpath.exists():
        z = np.load(cpath, allow_pickle=True)
        if list(z["names"]) == names:
            cached = (z["feats"], z["lens"])
    out = []
    for line in (root / "episodes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        z = np.load(root / r["npz"], allow_pickle=True)
        is_A = "pre_velocity" in z.files

        if is_A:
            if cached is not None:
                i0 = int(np.sum(cached[1][: len(out)]))
                feats = cached[0][i0: i0 + int(cached[1][len(out)])]
            else:
                pv = z["pre_velocity"].astype(np.float32)      # (T, 10, 50, 1024)
                feats = np.stack([process_tensor_idx_rel(process_tensor_idx_rel(pv[i], ch), cd)
                                  for i in range(pv.shape[0])])  # (T, dim)
            hidden = torch.from_numpy(feats.astype(np.float32))
            acts = z["actions"].astype(np.float32)              # (T, 50, 7)
            action_vectors = torch.from_numpy(acts.reshape(acts.shape[0], -1))  # (T, 350)
            raw = acts
        else:
            raw = z["actions_sampled"].astype(np.float32)       # (T, 10, 50, 7)
            hidden = torch.zeros((raw.shape[0], 1))             # 길이만 쓰이는 더미
            action_vectors = None

        hc = None
        if logs:
            hc = compute_hand_crafted_metrics(_Cfg, [{"actions": raw[i]} for i in range(raw.shape[0])],
                                              exec_horizon=r.get("exec_horizon", EXEC_HORIZON))

        out.append(Rollout(
            hidden_states=hidden,
            task_suite_name=r["suite"],
            task_id=gid[f"{r['suite']}/t{r['task']}"],
            task_description=r["language"],
            episode_idx=r["init"],
            episode_success=int(bool(r["success"])),
            mp4_path="",
            logs=hc,
            exec_horizon=r.get("exec_horizon", EXEC_HORIZON),
            action_vectors=action_vectors,
        ))
    if cache and cached is None and "pre_velocity" in np.load(root / names[0]).files:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cpath, feats=np.concatenate([r.hidden_states.numpy() for r in out]),
                 lens=np.array([r.hidden_states.shape[0] for r in out], np.int32),
                 names=np.array(names))
    out = set_task_min_step(out)
    if verbose:
        d = out[0].hidden_states.shape[-1]
        n_s = sum(r.episode_success for r in out)
        print(f"  {len(out)} 롤아웃 ({n_s} 성공), task {len(gid)}, 특징 {d}차원"
              f"  agg_hori={agg_hori} agg_diff={agg_diff}"
              + (f", 손수지표 {len(out[0].logs.columns)}열" if logs else ""), flush=True)
    return out, {v: k for k, v in gid.items()}
