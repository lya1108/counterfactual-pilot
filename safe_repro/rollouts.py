"""Our cond200 / holdout_ext episodes, converted into SAFE's own `Rollout` objects.

This is the ONLY data-side code we write. Everything downstream -- `failure_prob.model.indep`,
`failure_prob.model.lstm`, their losses, `failure_prob.utils.metrics`, `failure_prob.utils.conformal` --
is the official SAFE implementation, imported unchanged from `~/yuna/_ext/safe_official`.

WHAT MATCHES THE OFFICIAL PIPELINE

SAFE's pi0 loader (`failure_prob/data/pizero.py:33`) documents its per-call feature as

    pre_velocity  (10, 50, 1024)   = (denoising steps, action horizon, dim)

and `vla-safe/openpi` records it at `src/openpi/models/pi0.py:334-337`:

    cur_feat = suffix_out[:, -self.action_horizon:]   # <- stored
    v_t = self.action_out_proj(cur_feat)              # projection happens after

Our `xattn_detector/token_tap.py` taps the same tensor: the action expert's suffix hidden state, last
`chunk_size` positions, before the action head. So the extraction SITE is identical.

THE ONE DEVIATION (deliberate, and the reason this is called a preliminary reproduction)

Our stored `suf_tokens` is (n_calls, 50, 1024): the denoising axis was ALREADY averaged at collection
(`token_tap.pop(want_steps=("mean",))` returns `stack(suffix).mean(0)`). So `agg_diff` is pinned to Mean
here, while the paper's pi0 grid (Table 10, `scripts/batch_training/submit_pi0diff_libero.bash`) sweeps
agg_diff over {First, Last, First&Last} and never uses Mean.

`agg_hori` IS free: the horizon axis survives in `suf_tokens`, so First / Last / First&Last / Mean all
reproduce exactly. Order does not matter -- SAFE applies horizon first then diff, we have diff applied
first, and mean-over-diff commutes with any index-or-mean over horizon because they act on separate axes.

Closing the agg_diff axis needs re-collection storing the full (10, 50, 1024) per call.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

SAFE_ROOT = Path.home() / "yuna/_ext/safe_official"
if str(SAFE_ROOT) not in sys.path:
    sys.path.insert(0, str(SAFE_ROOT))

from failure_prob.data.utils import Rollout, process_tensor_idx_rel, set_task_min_step  # noqa: E402

# The four groups held out for every experiment in this project. Kept fixed on purpose: they are the
# test set of reward_guidance/detector.py and of xattn_detector/failure_heads.py, so SAFE is measured on
# exactly the tasks our own heads were measured on.
EVAL_GROUPS = ("libero_spatial/t9", "libero_object/t6", "libero_object/t0", "libero_goal/t2")

# SAFE's agg names -> the command string its `process_tensor_idx_rel` expects
AGG = {"First": 0.0, "Last": 1.0, "First&Last": "concat-2", "Mean": "mean"}


def load_rollouts(roots, agg_hori="Mean", verbose=True) -> list[Rollout]:
    """One SAFE Rollout per episode. `agg_hori` is applied by SAFE's own `process_tensor_idx_rel`."""
    cmd = AGG[agg_hori]
    group_ids, out = {}, []
    for root in roots:
        root = Path(root)
        for line in (root / "episodes.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            group = f"{r['suite']}/t{r['task']}"
            tid = group_ids.setdefault(group, len(group_ids))
            z = np.load(root / r["npz"])
            # (n_calls, 50, 1024) float16 -- the denoising axis was averaged at collection time
            tok = z["suf_tokens"].astype(np.float32)
            feats = np.stack([process_tensor_idx_rel(tok[i], cmd) for i in range(tok.shape[0])])
            out.append(Rollout(
                hidden_states=torch.from_numpy(feats.astype(np.float32)),
                task_suite_name=r["suite"],
                task_id=tid,
                task_description=r["language"],
                episode_idx=r["init"],
                episode_success=int(bool(r["success"])),
                mp4_path="",                      # only used by SAFE's video routines, which we do not run
                logs=None,
                exec_horizon=10,                  # our --exec 10, SAFE's `replan_steps`
                action_vectors=None,
            ))
    out = set_task_min_step(out)                  # SAFE's own per-task minimum length
    if verbose:
        d = out[0].hidden_states.shape[-1]
        print(f"  {len(out)} 롤아웃, task {len(group_ids)}, 특징 {d}차원 "
              f"(agg_hori={agg_hori}, agg_diff=Mean 고정)")
    return out, {v: k for k, v in group_ids.items()}


def seen_unseen_ids(id2group):
    unseen = sorted(i for i, g in id2group.items() if g in EVAL_GROUPS)
    seen = sorted(i for i, g in id2group.items() if g not in EVAL_GROUPS)
    return seen, unseen
