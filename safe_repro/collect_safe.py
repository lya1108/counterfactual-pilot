"""2단계 수집 -- SAFE 공식 pi0 레코드 형식 그대로, 기존 360 에피소드를 다시 돈다.

1단계는 `xattn_detector/collect_conditions.py` 가 모은 `data/cond200` + `data/holdout_ext` 를 썼다. 그 수집은
호출당 `suf_mean` (denoise 축을 이미 평균한 (50,1024)) 만 남겼기 때문에 SAFE 의 `diff_idx_rel` 축이 Mean 에
고정되고, 공식 스윕 9칸(`horizon_idx_rel` 3 x `diff_idx_rel` 3) 중 한 칸도 덮지 못했다. 행동 벡터도 없어서
`rnd` 와 `stac_single` 을 돌릴 수 없었다.

여기서 모으는 것은 `failure_prob/data/pizero.py:30-34` 가 적어 둔 공식 레코드와 같다.

    actions       (50, 7)        float64   <- 환경 단위 행동 청크 (우리는 float32)
    pre_velocity  (10, 50, 1024) float32   <- denoise 10 x horizon 50 x hidden (우리는 float16)
    raw_actions   (50, 32)       float32   <- 정규화된 전체 차원 청크
    state         (32,)          float32   <- 우리는 StateLogger 의 전체 상태 기록으로 대신한다

세트 둘을 따로 모은다. 공식 `submit_pi0diff_libero.bash` 도 롤아웃 세트를 둘 쓴다 --
`pi0-libero_10` (단일 샘플, 학습 탐지기와 embed/logpZO/rnd 전부) 와 `pi0-libero_10-temp0.5-sample10`
(오직 `train.log_precomputed_only=True` 인 다중 샘플 손수지표). 학습 탐지기는 10샘플 세트를 쓰지 않는다.

  모드 A  샘플 1개. `pre_velocity` + `actions` + `raw_actions` + `suf_mean`.
  모드 B  샘플 10개. 행동만 -- `actions_sampled` (10, 50, 7). 은닉상태는 저장하지 않는다.

`pre_img`/`pre_lang` 은 저장하지 않는다. SAFE 의 pi0 특징은 `pre_velocity` 뿐인데 그 둘이 1단계 에피소드당
17.8 MB 중 14 MB 를 차지했다.

재현성: 노이즈 시드는 `collect_conditions.py` 와 같은 `1000*tid + 17*init + t` 이다. 모드 B 의 노이즈
`randn((10, C, A))` 는 행 우선으로 채워지므로 **샘플 0 의 노이즈가 모드 A 의 노이즈와 같다**. 공식 손수지표가
`sampled_actions[:, 0, :, :]` 를 실행된 행동으로 쓰므로 여기서도 샘플 0 을 실행한다. 다만 bf16 커널은
배치 크기에 따라 수치가 달라지므로 두 세트의 궤적이 완전히 같지는 않다 -- 공식도 세트 둘을 따로 돌린다.

    conda activate fasi
    python safe_repro/collect_safe.py --mode A --out data/stage2_A
    python safe_repro/collect_safe.py --mode B --out data/stage2_B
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
sys.path.insert(0, str(ROOT / "xattn_detector"))
sys.path.insert(0, str(ROOT / "safe_detector"))
sys.path.insert(0, str(ROOT / "reward_guidance"))

import jb  # noqa: E402

jb.enter()

from fasi.envs.libero_env import LiberoTask  # noqa: E402

from conditions import StateLogger, evaluate  # noqa: E402
from token_tap import TokenTap  # noqa: E402
from vla_setup import make_vla  # noqa: E402

# 1단계가 쓴 바로 그 360 에피소드. 과제 구성과 분할을 그대로 유지하기 위해 새로 뽑지 않고 읽어 온다.
MANIFEST_SRC = (ROOT / "xattn_detector/data/cond200/episodes.jsonl",
                ROOT / "xattn_detector/data/holdout_ext/episodes.jsonl")

N_SAMPLES = 10  # 모드 B. 공식 경로 이름의 sample10


def manifest() -> list[tuple[str, int, int]]:
    """-> 1단계 에피소드 (suite, task, init), 과제별로 묶이도록 정렬."""
    eps: dict[tuple[str, int, int], bool] = {}
    for p in MANIFEST_SRC:
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                eps[(r["suite"], r["task"], r["init"])] = bool(r["success"])
    return sorted(eps)


def stage1_success() -> dict[tuple[str, int, int], bool]:
    out = {}
    for p in MANIFEST_SRC:
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["suite"], r["task"], r["init"])] = bool(r["success"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["A", "B"], required=True)
    ap.add_argument("--out", default=None, help="기본값 data/stage2_{mode}")
    ap.add_argument("--exec", type=int, default=10, dest="exec_h")
    ap.add_argument("--limit", type=int, default=0, help="소규모 검증용: 이 개수만 돌린다")
    ap.add_argument("--only", default="", help="소규모 검증용: 'suite/t{id}/i{init}' 쉼표 목록")
    args = ap.parse_args()

    out = HERE / (args.out or f"data/stage2_{args.mode}")
    out.mkdir(parents=True, exist_ok=True)
    index = out / "episodes.jsonl"
    done = set()
    if index.exists():
        for line in index.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["suite"], r["task"], r["init"]))

    todo = manifest()
    if args.only:
        want = set(args.only.split(","))
        todo = [e for e in todo if f"{e[0]}/t{e[1]}/i{e[2]}" in want]
    todo = [e for e in todo if e not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"모드 {args.mode}: {len(todo)} 에피소드 (이미 끝남 {len(done)}) -> {out}", flush=True)
    if not todo:
        return

    n_s = 1 if args.mode == "A" else N_SAMPLES
    vla = make_vla(batch=n_s)  # prefix 한 번 + suffix n_s 줄. 모드 B 에서 하위 배치 분할을 막는다
    tap = TokenTap(vla.policy, pool=2) if args.mode == "A" else None
    s1 = stage1_success()

    t_start = time.time()
    n = n_flip = 0
    task = None
    cur = None
    for suite, tid, init in todo:
        if cur != (suite, tid):
            if task is not None:
                task.close()
            task = LiberoTask(suite, tid)
            cur = (suite, tid)
        task.reset(init)
        log = StateLogger(task)
        call_step, suf_mean = [], []
        pre_velocity, actions, raw_actions, actions_sampled = [], [], [], []
        t, ok = 0, False
        while t < task.max_steps:
            ag = task.obs["agentview_image"][::-1, ::-1].copy()
            wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
            b = vla.batch_for(ag, wr, task.state8(), task.language)
            g = torch.Generator().manual_seed(1000 * tid + 17 * init + t)
            noise = torch.randn((n_s, vla.C, vla.A), generator=g)
            if tap is not None:
                tap.reset()
            env, xs = vla.denoise(b, noise, [], None, return_norm=True)
            a = env[0]  # 공식 손수지표가 sampled_actions[:, 0] 을 실행된 행동으로 쓴다
            if args.mode == "A":
                got = tap.pop(want_steps=("all",))
                pv = got["suf_all"].float().cpu().numpy()        # (10 denoise, 50 horizon, 1024)
                pre_velocity.append(pv.astype(np.float16))
                suf_mean.append(pv.mean(axis=(0, 1)).astype(np.float32))  # 1단계 suf_mean 과 같은 축소
                actions.append(a.astype(np.float32))             # (50, 7) 환경 단위
                raw_actions.append(xs[0].numpy().astype(np.float16))      # (50, 32) 정규화
            else:
                actions_sampled.append(env.astype(np.float32))   # (10, 50, 7)
            call_step.append(t)
            for j in range(args.exec_h):
                task.step(a[j])
                t += 1
                log.record(t)
                if task.success():
                    ok = True
                    break
            if ok:
                break

        packed = log.pack()
        _, onsets = evaluate(packed)
        steps = packed["step"]
        onset_steps = {c: (int(steps[v]) if v is not None else None) for c, v in onsets.items()}

        name = f"{suite}_t{tid}_i{init}"
        if args.mode == "A":
            extra = dict(pre_velocity=np.stack(pre_velocity), suf_mean=np.stack(suf_mean),
                         actions=np.stack(actions), raw_actions=np.stack(raw_actions))
        else:
            extra = dict(actions_sampled=np.stack(actions_sampled))
        np.savez(out / f"{name}.npz", call_step=np.asarray(call_step, np.int32), **packed, **extra)

        flip = s1.get((suite, tid, init)) is not None and bool(s1[(suite, tid, init)]) != ok
        n_flip += int(flip)
        rec = dict(suite=suite, task=tid, init=init, success=ok, n_steps=t, n_calls=len(call_step),
                   language=task.language, goal_names=[str(x) for x in packed["goal_names"]],
                   object_names=[str(x) for x in packed["object_names"]],
                   goal_objects=[str(x) for x in packed["goal_objects"]],
                   condition_onset_step=onset_steps, stage1_success=s1.get((suite, tid, init)),
                   flipped=flip, npz=f"{name}.npz", exec_horizon=args.exec_h, n_samples=n_s)
        with open(index, "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
        el = time.time() - t_start
        print(f"  [{n}/{len(todo)}] {name} {'S' if ok else 'F'} steps={t} calls={len(call_step)}"
              f"{' FLIP' if flip else ''}  ({el:.0f}s, {el / n:.1f}s/ep)", flush=True)

    if task is not None:
        task.close()
    if tap is not None:
        tap.close()
    mb = sum(f.stat().st_size for f in out.glob("*.npz")) / 1e6
    print(f"\n{n} 에피소드 -> {out}   {mb:.0f} MB   1단계 대비 성공/실패 뒤집힘 {n_flip}/{n}")


if __name__ == "__main__":
    main()
