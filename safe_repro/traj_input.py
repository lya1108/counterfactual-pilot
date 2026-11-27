"""미래 Action Trajectory 를 Failure Predictor 입력에 더하면 사전 예측이 좋아지는가.

묻는 것은 하나다. π0.5 가 호출 k 에서 **지금 생성한 50 스텝 청크** 를 latent 과 함께 넣으면,
물리적 실패가 최소 L 스텝 남은 시점의 AUROC 가 오르는가.

arm (특징 블록만 다르고 머리·최적화·학습 모집단은 전부 동일)
  latent        suf_mean (1024).  현재 Ours. 기준 0.6119.
  action        행동 청크만.
  lat+act       두 블록 접합.
  lat+act_res   [latent, a - a_hat(latent)].  latent 으로 설명되는 부분을 뺀 **나머지만** 더한다.
                suf_mean 이 이미 청크를 R2=0.71 로 설명하므로, 그냥 접합하면 더해지는 것이 거의
                중복이다. 잔차는 '청크 중 latent 이 모르는 부분' 만 남긴다.

행동 부호화 (전부 `raw_actions` (T,50,32) 정규화 공간. 환경 단위는 축마다 스케일이 달라 쓰지 않는다)
  exec10   실제 실행되는 앞 10 스텝          (320)
  full50   50 스텝을 5 씩 묶어 10 블록 평균   (320)   <- '미래 궤적' 전체
  summ     50 스텝 요약: 평균·표준편차·누적·끝-처음 (128)

부호화 선택은 **학습 과제 안 4-겹 교차검증**으로만 한다. 고정 홀드아웃 4과제는 어떤 선택에도 쓰지 않고
최종 평가에만 쓴다. 평가는 기존과 같은 사전 예측 프로토콜(호출 인덱스 맞춤 k=1..7, 실패는 사건이 L
스텝 이상 남은 호출만 양성)이고, 홀드아웃 난수열도 pre_improve 와 같은 3000+rep 이라 직접 비교된다.

누출 차단: 청크는 관측 o_k 만으로 계산되므로 미래 관측이 아니다. StateLogger 배열(eef/obj_pos 등)은
전 구간 저장이라 **쓰지 않는다**. 정규화 통계와 잔차 회귀는 학습 분할에서만 적합한다.

    conda activate fasi
    python safe_repro/traj_input.py --stage main
    python safe_repro/traj_input.py --stage final --arms latent,lat+act_res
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
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"):
    sys.path.insert(0, str(p))

import pre_improve as PI                    # noqa: E402
from pre_label import per_task_ci           # noqa: E402

DATA = HERE / "data/stage2_A"
OUT = HERE / "results_early"
L_MAIN, KMIN, KMAX = PI.L_MAIN, PI.KMIN, PI.KMAX
ENCS = ("exec10", "full50", "summ")
ARMS = ("latent", "action", "lat+act", "lat+act_res", "clock")
FIXED_HOLDOUT = ("libero_goal/t2", "libero_object/t0", "libero_object/t6", "libero_spatial/t9")
RIDGE = 1e3


# ---------------------------------------------------------------- 행동 특징

def load_actions(id2g):
    """-> {(task_id, init): (T, d) }  부호화별 사전."""
    name = id2g if isinstance(next(iter(id2g)), (int, np.integer)) else {v: k for k, v in id2g.items()}
    g2id = {v: k for k, v in name.items()}
    out = {e: {} for e in ENCS}
    for line in (DATA / "episodes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (g2id[f"{r['suite']}/t{r['task']}"], r["init"])
        a = np.load(DATA / r["npz"])["raw_actions"].astype(np.float32)   # (T,50,32)
        out["exec10"][key] = a[:, :10, :].reshape(len(a), -1)
        out["full50"][key] = a.reshape(len(a), 10, 5, 32).mean(2).reshape(len(a), -1)
        out["summ"][key] = np.concatenate(
            [a.mean(1), a.std(1), a.sum(1), a[:, -1] - a[:, 0]], 1)
    return out


def blocks(rolls, ACT, enc):
    """-> (latent 리스트, action 리스트) 롤아웃 순서대로."""
    Ls = [r.hidden_states.numpy().astype(np.float32) for r in rolls]
    As = [ACT[enc][(r.task_id, r.episode_idx)][: len(l)] for r, l in zip(rolls, Ls)]
    return Ls, As


def zstat(mats):
    A = np.concatenate(mats)
    return A.mean(0), A.std(0) + 1e-6


def design(rolls, Ls, As, arm, st):
    """arm 에 맞는 특징 행렬을 롤아웃별로 만든다. st 는 학습 분할에서 뽑은 통계."""
    lm, ls, am, asd, W = st
    out = []
    for l, a in zip(Ls, As):
        lz = (l - lm) / ls
        az = (a - am) / asd
        if arm == "latent":
            out.append(lz)
        elif arm == "action":
            out.append(az)
        elif arm == "lat+act":
            out.append(np.concatenate([lz, az], 1))
        elif arm == "lat+act_res":
            out.append(np.concatenate([lz, az - lz @ W], 1))
        else:
            raise ValueError(arm)
    return out


def train_stats(Ls, As, arm):
    lm, ls = zstat(Ls)
    am, asd = zstat(As)
    W = None
    if arm == "lat+act_res":
        Lz = (np.concatenate(Ls) - lm) / ls
        Az = (np.concatenate(As) - am) / asd
        W = np.linalg.solve(Lz.T @ Lz + RIDGE * np.eye(Lz.shape[1]), Lz.T @ Az).astype(np.float32)
    return lm, ls, am, asd, W


def fit_arm(tr, te, ACT, enc, arm, ons, seed, device):
    """현재 Ours 와 같은 목적함수: 실패 에피소드의 모든 호출이 양성, 클래스 가중 BCE, wd=1.0."""
    if arm == "clock":
        return [np.arange(len(r.hidden_states), dtype=float) for r in te]
    Ltr, Atr = blocks(tr, ACT, enc)
    st = train_stats(Ltr, Atr, arm)
    Xtr = design(tr, Ltr, Atr, arm, st)
    X = np.concatenate(Xtr)
    y = np.concatenate([np.full(len(x), 0.0 if r.episode_success else 1.0, np.float32)
                        for r, x in zip(tr, Xtr)])
    w = np.ones(len(X), np.float32)
    net = PI.fit_linear(X, y, w, 1.0, seed, device)
    Lte, Ate = blocks(te, ACT, enc)
    Xte = design(te, Lte, Ate, arm, st)
    with torch.no_grad():
        return [net(torch.from_numpy(x).to(device))[:, 0].cpu().numpy() for x in Xte]


# ---------------------------------------------------------------- 주 실험

def pick_enc(tr, ACT, arm, ons, L, seed, device, folds=4):
    """학습 과제만으로 부호화를 고른다. 고정 홀드아웃도, 바깥 홀드아웃도 보지 않는다."""
    if arm in ("latent", "clock"):
        return "exec10", {}
    ts = sorted({r.task_id for r in tr})
    rng = np.random.default_rng(7)
    perm = rng.permutation(ts)
    sc = {}
    for enc in ENCS:
        v = []
        for f in range(folds):
            ho = set(perm[f::folds].tolist())
            a = [r for r in tr if r.task_id not in ho]
            b = [r for r in tr if r.task_id in ho]
            if not b or not a:
                continue
            s = fit_arm(a, b, ACT, enc, arm, ons, seed, device)
            _, m = PI.pre_macro(b, s, ons, L)
            if np.isfinite(m):
                v.append(m)
        sc[enc] = float(np.mean(v)) if v else np.nan
    best = max(sc, key=lambda e: (-np.inf if np.isnan(sc[e]) else sc[e]))
    return best, sc


def main_run(repeats=12, L=L_MAIN, seed=0, device="cuda"):
    rs, id2g, ons = PI.load()
    ACT = load_actions(id2g)
    name = id2g if isinstance(next(iter(id2g)), (int, np.integer)) else {v: k for k, v in id2g.items()}
    print(f"롤아웃 {len(rs)}  행동 부호화 " +
          ", ".join(f"{e}={ACT[e][next(iter(ACT[e]))].shape[1]}차원" for e in ENCS), flush=True)
    tasks = sorted({r.task_id for r in rs})
    rec = []
    for rep in range(repeats):
        rng = np.random.default_rng(3000 + rep)
        hold = set(rng.choice(tasks, 4, replace=False).tolist())
        tr = [r for r in rs if r.task_id not in hold]
        te = [r for r in rs if r.task_id in hold]
        line = []
        for arm in ARMS:
            enc, cv = pick_enc(tr, ACT, arm, ons, L, seed, device)
            sc = fit_arm(tr, te, ACT, enc, arm, ons, seed, device)
            row = dict(rep=rep, arm=arm, enc=enc,
                       holdout=",".join(sorted(name[t] for t in hold)),
                       **{f"cv_{k}": v for k, v in cv.items()})
            for LL in (10, 20, 30, 50):
                p, m = PI.pre_macro(te, sc, ons, LL)
                row[f"macro_L{LL}"], row[f"pooled_L{LL}"] = m, p
            rec.append(row)
            line.append(f"{arm}({enc[:4]}) {row['macro_L20']:.3f}")
        print(f"  [{rep+1}/{repeats}] " + "  ".join(line), flush=True)
    d = pd.DataFrame(rec)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "traj_input.csv", index=False)

    base = d[d.arm == "latent"].set_index("rep")
    print(f"\n=== 사전 예측 task-macro AUROC, 무작위 4과제 홀드아웃 {repeats}회 ===")
    print(f"  {'arm':<13s}{'L=10':>8s}{'L=20':>16s}{'L=30':>8s}{'L=50':>8s}   latent 대비 (L=20)")
    for arm in ARMS:
        g = d[d.arm == arm]
        s = g.set_index("rep")
        x = (s.macro_L20 - base.macro_L20).dropna()
        w, n = int((x > 0).sum()), int((x != 0).sum())
        p = stats.binomtest(w, n, 0.5).pvalue if n else float("nan")
        cmp_ = "" if arm == "latent" else f"{x.mean():+.4f} ({w}/{n}, p={p:.3f})"
        print(f"  {arm:<13s}{g.macro_L10.mean():8.4f}{g.macro_L20.mean():10.4f}±{g.macro_L20.std():.3f}"
              f"{g.macro_L30.mean():8.4f}{g.macro_L50.mean():8.4f}   {cmp_}")
    print("\n  고른 부호화 분포:")
    for arm in ("action", "lat+act", "lat+act_res"):
        print(f"    {arm:<13s}" + "  ".join(f"{k}:{v}" for k, v in
                                            d[d.arm == arm].enc.value_counts().items()))
    print(f"\n저장 -> {OUT/'traj_input.csv'}")
    return d


def final_run(arms, L=L_MAIN, seed=0, device="cuda", n_boot=1000):
    rs, id2g, ons = PI.load()
    ACT = load_actions(id2g)
    name = id2g if isinstance(next(iter(id2g)), (int, np.integer)) else {v: k for k, v in id2g.items()}
    hold = {t for t, nm in name.items() if nm in FIXED_HOLDOUT}
    tr = [r for r in rs if r.task_id not in hold]
    te = [r for r in rs if r.task_id in hold]
    print(f"고정 홀드아웃 {sorted(name[t] for t in hold)}  학습 {len(tr)} / 평가 {len(te)}")
    for arm in arms:
        enc, _ = pick_enc(tr, ACT, arm, ons, L, seed, device)
        sc = fit_arm(tr, te, ACT, enc, arm, ons, seed, device)
        p, m = PI.pre_macro(te, sc, ons, L)
        d = per_task_ci(te, sc, ons, L, n_boot, seed)
        d["task"] = d.task.map(name)
        print(f"\n--- {arm} (부호화 {enc}, 학습 과제 CV 로만 고름) ---  "
              f"pooled {p:.4f}  task-macro {m:.4f}")
        print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        ok = d.auroc.notna()
        print(f"  산출 가능한 과제 {int(ok.sum())}/{len(d)}   CI 하한>0.5 {int((d.lo > 0.5).sum())}")
        d.to_csv(OUT / f"traj_input_final_{arm.replace('+','_')}.csv", index=False)


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main", choices=["main", "final"])
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--arms", default="latent,lat+act_res")
    ap.add_argument("--L", type=int, default=L_MAIN)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.stage == "main":
        main_run(a.repeats, a.L, device=a.device)
    else:
        final_run([x for x in a.arms.split(",") if x], a.L, device=a.device)


if __name__ == "__main__":
    cli()
