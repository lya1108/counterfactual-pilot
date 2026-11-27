"""집계 9칸의 특징 캐시를 한 번의 디스크 통과로 만든다.

`rollouts2.load_rollouts` 는 칸마다 `pre_velocity` 를 다시 읽는다. 세트 A 가 9.2 GB 이므로 9칸이면 83 GB
를 읽는다. 여기서는 에피소드마다 한 번만 읽고 9칸을 동시에 만든다 -- 9.2 GB 한 번이면 끝난다.
캐시 형식은 `rollouts2._cache_path` 와 같다 (feats, lens, names).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rollouts2 as R2  # noqa: E402
from failure_prob.data.utils import process_tensor_idx_rel  # noqa: E402

CELLS = [(h, d) for h in R2.OFFICIAL_AGGS for d in R2.OFFICIAL_AGGS]


def main(root=None):
    root = Path(root or HERE / "data/stage2_A")
    names = [json.loads(l)["npz"] for l in (root / "episodes.jsonl").read_text().splitlines() if l.strip()]
    todo = [(h, d) for h, d in CELLS if not R2._cache_path(root, h, d).exists()]
    if not todo:
        print("이미 전부 있음")
        return
    print(f"{len(names)} 에피소드 x {len(todo)} 칸", flush=True)
    buf = {c: [] for c in todo}
    lens = []
    t0 = time.time()
    for i, nm in enumerate(names):
        pv = np.load(root / nm)["pre_velocity"].astype(np.float32)   # (T, 10, 50, 1024)
        lens.append(pv.shape[0])
        hcache = {}
        for h, d in todo:
            if h not in hcache:
                hcache[h] = np.stack([process_tensor_idx_rel(pv[t], R2.AGG[h]) for t in range(pv.shape[0])])
            buf[(h, d)].append(np.stack([process_tensor_idx_rel(x, R2.AGG[d]) for x in hcache[h]]))
        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{len(names)}  ({time.time()-t0:.0f}s)", flush=True)
    lens = np.array(lens, np.int32)
    for c, parts in buf.items():
        p = R2._cache_path(root, *c)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, feats=np.concatenate(parts).astype(np.float32), lens=lens, names=np.array(names))
        print(f"  {c[0]}/{c[1]:11s} -> {p.name}  {p.stat().st_size/1e6:.0f} MB", flush=True)
    print(f"끝 ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main(*sys.argv[1:])
