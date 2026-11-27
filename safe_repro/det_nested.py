"""중첩 LOTO Ours 점수: 평가 과제 A 마다, 개발 과제 B 의 점수를 A·B 를 둘 다 뺀 18 과제로 학습한 Ours 로 낸다.
-> 임계값을 개발 과제에서 고를 때 A 의 라벨이 간접적으로도 들어가지 않는다. Ours 설정은 그대로(PI.fit_linear, wd 1.0, seed 0)."""
import os, sys, pickle
from pathlib import Path
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"): sys.path.insert(0, str(p))
import pre_improve as PI
OUT = HERE / "results_detect"; dev = "cuda" if torch.cuda.is_available() else "cpu"
C = pickle.load(open(OUT / "episodes_cache.pkl", "rb")); tasks = sorted({t for t, _ in C})
X = {t: np.concatenate([C[k]["suf"] for k in C if k[0] == t]) for t in tasks}
Y = {t: np.concatenate([np.full(len(C[k]["suf"]), float(not C[k]["success"]), np.float32) for k in C if k[0] == t]) for t in tasks}
rows = []
for A in tasks:
    for B in tasks:
        if B == A: continue
        tr = [t for t in tasks if t not in (A, B)]; M = np.concatenate([X[t] for t in tr]); mu, sd = M.mean(0), M.std(0) + 1e-6
        net = PI.fit_linear((M - mu) / sd, np.concatenate([Y[t] for t in tr]), np.ones(len(M), np.float32), 1.0, 0, dev)
        with torch.no_grad():
            for k in [k for k in C if k[0] == B]:
                s = net(torch.from_numpy((C[k]["suf"] - mu) / sd).to(dev))[:, 0].cpu().numpy()
                rows += [(A, B, k[1], i, float(v)) for i, v in enumerate(s)]
    print(A, flush=True)
pd.DataFrame(rows, columns=["eval_task", "task", "init", "k", "score"]).to_csv(OUT / "ours_nested.csv.gz", index=False)
