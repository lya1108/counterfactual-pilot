"""사전 예측 성능을 올린다 -- 특징이 아니라 **학습 라벨과 모집단**을 고친다.

진단. 현재 Ours 는 `ytr = not success` 를 에피소드의 **모든 호출**에 뿌린다. 그 결과 양성 행 6446 개 중
76.1% 가 사건 이후 행이고, 평가 모집단(호출 k=1..7, onset-10k>=L) 안에 드는 것은 10.7% 뿐이다.
전형적 실패 에피소드는 호출 28 개인데 사건 이전은 앞 6 개다. 즉 '이미 실패해 허우적거리는 중' 으로
학습시켜 놓고 '20 스텝 뒤에 실패할까' 로 평가해 왔다. 특징 탐색이 전부 막힌 이유가 여기 있을 수 있다.

덧붙여 라벨을 전부 뿌리면 과제별 **기저 실패율**이 그대로 신호가 된다. 과제 안에서는 아무것도 가르지
못해도 '이 과제는 70% 실패' 를 외우면 pooled 는 오르고 task-macro 는 안 오른다. 과제 전이가 안 되는
것과 같은 얼굴이다.

arm 은 전부 같은 특징(Mean/Mean suf_mean), 같은 머리(선형), 같은 최적화(wd=1.0, 300 epoch)를 쓴다.
**다른 것은 어떤 행을 어떤 라벨로 학습하느냐뿐이다.**

  base       현재 Ours. 모든 호출, 실패면 전부 양성.
  pre_only   사건이 L 스텝 이상 남은 호출만 양성. 사건 이후 행은 버린다. 성공은 전부 음성.
  pre_match  학습 모집단을 평가 모집단과 **정확히** 같게 (k 범위까지 맞춤).
  pre_bal    pre_only + 과제별·클래스별 가중 균등화. 기저 실패율을 외우지 못하게 한다.
  hazard     사건이 가까울수록 1 에 가까운 연속 라벨 exp(-(onset-10k)/tau). 끊지 않고 기울인다.
  clock      대조군. 호출 인덱스를 맞췄으면 정확히 0.500 이어야 한다.

평가는 기존과 동일한 사전 예측 프로토콜이다. 무작위 4과제 홀드아웃 12 회, 난수열도 pre_improve 와
같은 3000+rep 이라 raw 0.6119 와 직접 비교된다. 고정 홀드아웃 4과제는 선택에 쓰지 않는다.

    conda activate fasi
    python safe_repro/pre_label.py --stage main
    python safe_repro/pre_label.py --stage final    # 고정 홀드아웃, 과제별 CI (최종 평가만)
"""
from __future__ import annotations

import argparse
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

import pre_improve as PI          # noqa: E402  load/zstats/fit_linear/pre_macro/lead_at_far
from hyp2_threshold import auroc  # noqa: E402

OUT = HERE / "results_early"
L_MAIN = PI.L_MAIN                # 20
KMIN, KMAX = PI.KMIN, PI.KMAX     # 1, 8
TAU = 50.0
FIXED_HOLDOUT = ("libero_goal/t2", "libero_object/t0", "libero_object/t6", "libero_spatial/t9")
ARMS = ("base", "pre_only", "pre_match", "pre_bal", "hazard", "clock")


# ---------------------------------------------------------------- 학습 행 구성

def rows(rolls, ons, arm, mu, sd, L):
    """-> (X, y, w). arm 마다 **어떤 호출을 어떤 라벨로** 쓰는지만 다르다."""
    X, y, w, tid, cls = [], [], [], [], []
    for r in rolls:
        x = (r.hidden_states.numpy().astype(np.float32) - mu) / sd
        T = len(x)
        o = ons.get((r.task_id, r.episode_idx))
        suc = bool(r.episode_success)
        for k in range(T):
            lead = None if (suc or o is None) else o - 10 * k
            if arm == "base":
                pass                                   # 전부 쓴다
            elif arm in ("pre_only", "pre_bal"):
                if not suc and (lead is None or lead < L):
                    continue                           # 사건 이후·사건 임박은 버린다
            elif arm == "pre_match":
                if not (KMIN <= k < KMAX):
                    continue
                if not suc and (lead is None or lead < L):
                    continue
            elif arm == "hazard":
                if not suc and (lead is None or lead < 0):
                    continue
            if suc:
                t = 0.0
            elif arm == "hazard":
                t = float(np.exp(-max(lead, 0) / TAU))
            else:
                t = 1.0
            X.append(x[k]); y.append(t); w.append(1.0)
            tid.append(r.task_id); cls.append(0 if suc else 1)
    X = np.asarray(X, np.float32); y = np.asarray(y, np.float32)
    w = np.asarray(w, np.float32); tid = np.asarray(tid); cls = np.asarray(cls)
    if arm == "pre_bal":
        # 과제마다 같은 무게, 과제 안에서 두 클래스도 같은 무게.
        # 이러면 '이 과제는 자주 실패한다' 를 외워도 손실이 안 줄어든다.
        for t in np.unique(tid):
            m = tid == t
            for c in (0, 1):
                mc = m & (cls == c)
                if mc.sum():
                    w[mc] = 1.0 / (mc.sum() * 2 * len(np.unique(tid)))
        w *= len(w) / w.sum()
    return X, y, w


def fit_score(tr, te, ons, arm, L, seed, device):
    if arm == "clock":
        return [np.arange(len(r.hidden_states), dtype=float) for r in te]
    mu, sd = PI.zstats(tr)
    X, y, w = rows(tr, ons, arm, mu, sd, L)
    if len(X) < 50 or (y > 0).sum() < 10:
        return None
    net = PI.fit_linear(X, y, w, 1.0, seed, device)
    with torch.no_grad():
        return [net(torch.from_numpy((r.hidden_states.numpy().astype(np.float32) - mu) / sd)
                    .to(device))[:, 0].cpu().numpy() for r in te]


# ---------------------------------------------------------------- 주 실험

def main_run(repeats=12, L=L_MAIN, seed=0, device="cuda"):
    rs, id2g, ons = PI.load()
    tasks = sorted({r.task_id for r in rs})
    name = id2g if isinstance(next(iter(id2g)), (int, np.integer)) else {v: k for k, v in id2g.items()}
    rec = []
    for rep in range(repeats):
        rng = np.random.default_rng(3000 + rep)
        hold = set(rng.choice(tasks, 4, replace=False).tolist())
        tr = [r for r in rs if r.task_id not in hold]
        te = [r for r in rs if r.task_id in hold]
        line = []
        for arm in ARMS:
            sc = fit_score(tr, te, ons, arm, L, seed, device)
            if sc is None:
                rec.append(dict(rep=rep, arm=arm, err="rows")); continue
            row = dict(rep=rep, arm=arm, holdout=",".join(sorted(name[t] for t in hold)))
            for LL in (10, 20, 30, 50):
                p, m = PI.pre_macro(te, sc, ons, LL)
                row[f"macro_L{LL}"], row[f"pooled_L{LL}"] = m, p
            sc_tr = fit_score(tr, tr, ons, arm, L, seed, device)
            if sc_tr is not None:
                rc, ld, fa = PI.lead_at_far(tr, sc_tr, te, sc, ons)
                row.update(pre_recall=rc, lead_med=ld, far=fa)
            rec.append(row); line.append(f"{arm} {row['macro_L20']:.3f}")
        print(f"  [{rep+1}/{repeats}] " + "  ".join(line), flush=True)
    d = pd.DataFrame(rec)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "pre_label.csv", index=False)

    ok = d[d.get("err").isna()] if "err" in d else d
    base = ok[ok.arm == "base"].set_index("rep")
    print(f"\n=== 사전 예측 task-macro AUROC, 무작위 4과제 홀드아웃 {repeats}회 "
          f"(고정 홀드아웃 미사용) ===")
    print(f"  {'arm':<11s}{'L=10':>8s}{'L=20':>16s}{'L=30':>8s}{'L=50':>8s}"
          f"{'사건전recall':>13s}{'리드중앙':>10s}{'FAR':>8s}   base 대비")
    for arm in ARMS:
        g = ok[ok.arm == arm]
        if g.empty:
            continue
        s = g.set_index("rep")
        df_ = (s.macro_L20 - base.macro_L20).dropna()
        w = int((df_ > 0).sum()); n = int((df_ != 0).sum())
        p = stats.binomtest(w, n, 0.5).pvalue if n else float("nan")
        cmp_ = "" if arm == "base" else f"{df_.mean():+.4f} ({w}/{n}, p={p:.3f})"
        print(f"  {arm:<11s}{g.macro_L10.mean():8.4f}{g.macro_L20.mean():10.4f}"
              f"±{g.macro_L20.std():.3f}{g.macro_L30.mean():8.4f}{g.macro_L50.mean():8.4f}"
              f"{g.get('pre_recall', pd.Series(dtype=float)).mean():13.3f}"
              f"{g.get('lead_med', pd.Series(dtype=float)).mean():10.1f}"
              f"{g.get('far', pd.Series(dtype=float)).mean():8.3f}   {cmp_}")
    print(f"\n저장 -> {OUT/'pre_label.csv'}")
    return d


# ---------------------------------------------------------------- 최종 평가

def per_task_ci(te, sc, ons, L, n_boot=1000, seed=0):
    """과제별 **호출 맞춤** AUROC + 에피소드 단위 부트스트랩 CI, 그리고 산출 가능한 과제 수."""
    rng = np.random.default_rng(seed)
    by = {}
    for r, s in zip(te, sc):
        o = ons.get((r.task_id, r.episode_idx))
        for k in range(KMIN, min(KMAX, len(s))):
            if r.episode_success:
                by.setdefault(r.task_id, []).append((r.episode_idx, k, s[k], 0))
            elif o is not None and o - 10 * k >= L:
                by.setdefault(r.task_id, []).append((r.episode_idx, k, s[k], 1))
    out = []
    for t, v in by.items():
        d = pd.DataFrame(v, columns=["init", "k", "score", "y"])
        a = _macro_k(d)
        pe, ne = d[d.y == 1].init.unique(), d[d.y == 0].init.unique()
        if not np.isfinite(a) or len(pe) < 3 or len(ne) < 3:
            out.append(dict(task=t, auroc=a, lo=np.nan, hi=np.nan,
                            n_pos_ep=len(pe), n_neg_ep=len(ne))); continue
        grp = {i: g for i, g in d.groupby("init")}
        bs = [_macro_k(pd.concat([grp[i] for i in list(rng.choice(pe, len(pe))) +
                                  list(rng.choice(ne, len(ne)))])) for _ in range(n_boot)]
        bs = np.asarray(bs, float)
        out.append(dict(task=t, auroc=a, lo=np.nanpercentile(bs, 2.5),
                        hi=np.nanpercentile(bs, 97.5), n_pos_ep=len(pe), n_neg_ep=len(ne)))
    return pd.DataFrame(out)


def _macro_k(d):
    a = []
    for k, g in d.groupby("k"):
        p, n = g[g.y == 1].score, g[g.y == 0].score
        if len(p) >= 3 and len(n) >= 3:
            a.append(auroc(p, n))
    return float(np.nanmean(a)) if a else np.nan


def final_run(arms, L=L_MAIN, seed=0, device="cuda", n_boot=1000):
    """고정 홀드아웃 4과제. **선택은 이미 끝난 뒤의 최종 평가에만** 쓴다."""
    rs, id2g, ons = PI.load()
    name = id2g if isinstance(next(iter(id2g)), (int, np.integer)) else {v: k for k, v in id2g.items()}
    hold = {t for t, nm in name.items() if nm in FIXED_HOLDOUT}
    tr = [r for r in rs if r.task_id not in hold]
    te = [r for r in rs if r.task_id in hold]
    print(f"고정 홀드아웃 {sorted(name[t] for t in hold)}  학습 {len(tr)} / 평가 {len(te)} 롤아웃")
    for arm in arms:
        sc = fit_score(tr, te, ons, arm, L, seed, device)
        if sc is None:
            print(f"  {arm}: 행 부족"); continue
        p, m = PI.pre_macro(te, sc, ons, L)
        d = per_task_ci(te, sc, ons, L, n_boot, seed)
        d["task"] = d.task.map(name)
        print(f"\n--- {arm} ---  pooled {p:.4f}  task-macro(k평균) {m:.4f}")
        print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        okm = d.auroc.notna()
        print(f"  산출 가능한 과제 {int(okm.sum())}/{len(d)}   "
              f"CI 하한>0.5 {int((d.lo > 0.5).sum())}   평균 {d.auroc[okm].mean():.4f}")
        d.to_csv(OUT / f"pre_label_final_{arm}.csv", index=False)


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main", choices=["main", "final"])
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--arms", default="", help="final 단계에서 평가할 arm 쉼표 목록")
    ap.add_argument("--L", type=int, default=L_MAIN)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.stage == "main":
        main_run(a.repeats, a.L, device=a.device)
    else:
        final_run(tuple(x for x in a.arms.split(",") if x) or ("base",), a.L, device=a.device)


if __name__ == "__main__":
    cli()
