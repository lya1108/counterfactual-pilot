"""사전 예측(pre-event) 성능 개선 -- 진단과 방법.

진단이 먼저인 이유. 지난번 '과제별 머리의 가중치 코사인 +0.047' 은 1024차원에서 잡음 바닥(≈0.031)과
구별이 안 돼 판정에 쓸 수 없었다. 여기서는 두 가지를 고친다.

  (1) 가중치 대신 **평균차 방향** d_t = mean(사건 전 실패 특징) - mean(성공 특징) 을 쓴다.
      학습된 가중치보다 훨씬 잘 조건지어진 추정량이다.
  (2) **분할-반분 신뢰도**를 기준선으로 둔다. 같은 과제를 두 반쪽으로 나눠 각각 d 를 구해 코사인을 잰다.
      과제 안 신뢰도가 높은데 과제 사이가 낮으면 '방향이 정말 다르다'. 과제 안도 낮으면 '추정이 잡음'이다.
      이 기준선이 없으면 두 경우를 구분할 수 없다.

방법들은 전부 진단에서 나온 것이지 격자 탐색이 아니다.
  raw          현재 Ours (학습분할 mu/sd 로 표준화한 x_k)
  ep_center    x_k - x_0   에피소드 자신의 첫 호출을 빼서 장면 구성과 과제 정체성을 제거.
               '실행이 만들어낸 변화' 만 남긴다. 지난번 self 는 점수 공간이었고 이건 특징 공간이다.
  step_delta   [x_k - x_0, x_k - x_{k-1}]  위에 직전 호출 대비 변화까지
  task_center  x_k - mu_task  (라벨 미사용, 전이적). 학습과 평가 **양쪽 모두** 과제 중심화한다.
               지난번 task_feat_z 는 평가에서만 바꿔 학습 좌표계와 어긋났다. 그 결함을 고친 판본이다.
  pca{d}       학습 과제에서 적합한 PCA 로 d 차원 축소 후 선형 머리. 1024차원에서 과제당 ~50 에피소드로는
               방향 추정이 잡음에 묻히므로 차원을 줄여 분산을 낮춘다.

평가: 무작위 4과제 홀드아웃 12회, 사건 전 task-macro AUROC (리드 L 층화) + 리드 시간.
고정 홀드아웃 4과제는 어떤 선택에도 쓰지 않는다.

    conda activate fasi
    python safe_repro/pre_improve.py --stage diag
    python safe_repro/pre_improve.py --stage methods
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

HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"):
    sys.path.insert(0, str(p))

import rollouts2 as R2  # noqa: E402
from hyp2_threshold import DATA, auroc, onsets  # noqa: E402

CELL = ("Mean", "Mean")
KMAX = 8
L_MAIN = 20


def load():
    rs, id2g = R2.load_rollouts(DATA, CELL[0], CELL[1], verbose=False)
    ons = onsets(id2g)
    return rs, id2g, ons


def pre_calls(r, ons, L, kmax=KMAX):
    """그 롤아웃에서 평가에 쓰는 호출 인덱스. 실패는 사건이 L 스텝 이상 남은 호출만."""
    T = min(kmax, r.hidden_states.shape[0])
    if r.episode_success:
        return list(range(T))
    o = ons.get((r.task_id, r.episode_idx))
    if o is None:
        return []
    return [k for k in range(T) if o - 10 * k >= L]


def diff_direction(rolls, ons, L, X):
    """d_t = 사건 전 실패 특징 평균 - 성공 특징 평균 (같은 호출 인덱스 집합에서)."""
    f, s = [], []
    for r in rolls:
        ks = pre_calls(r, ons, L)
        if not ks:
            continue
        v = X[id(r)][ks]
        (s if r.episode_success else f).append(v.mean(0))
    if len(f) < 3 or len(s) < 3:
        return None
    d = np.mean(f, 0) - np.mean(s, 0)
    n = np.linalg.norm(d)
    return d / n if n > 1e-9 else None


def diag(rs, id2g, ons, L=L_MAIN):
    X = {id(r): r.hidden_states.numpy().astype(np.float64) for r in rs}
    # 학습분할 전체로 표준화 -- 축 척도 때문에 코사인이 왜곡되지 않게
    A = np.concatenate([X[id(r)] for r in rs])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    for r in rs:
        X[id(r)] = (X[id(r)] - mu) / sd

    tasks = sorted({r.task_id for r in rs})
    D, half = {}, {}
    rng = np.random.default_rng(0)
    for t in tasks:
        sub = [r for r in rs if r.task_id == t]
        d = diff_direction(sub, ons, L, X)
        if d is None:
            continue
        D[t] = d
        idx = rng.permutation(len(sub))
        a = diff_direction([sub[i] for i in idx[::2]], ons, L, X)
        b = diff_direction([sub[i] for i in idx[1::2]], ons, L, X)
        if a is not None and b is not None:
            half[t] = float(a @ b)

    ts = sorted(D)
    M = np.stack([D[t] for t in ts])
    C = M @ M.T
    iu = np.triu_indices(len(ts), 1)
    dim = M.shape[1]
    print(f"=== 실패 방향의 과제 간 일치 (L={L}, 과제 {len(ts)}개, {dim}차원) ===")
    print(f"  잡음 바닥 (무작위 두 방향의 코사인 표준편차) ≈ {1/np.sqrt(dim):.3f}\n")
    print(f"  과제 '안' 분할-반분 코사인   중앙 {np.median(list(half.values())):+.3f}  "
          f"(사분위 {np.percentile(list(half.values()), 25):+.3f} ~ "
          f"{np.percentile(list(half.values()), 75):+.3f})   <- 추정 신뢰도")
    print(f"  과제 '사이' 쌍 코사인        중앙 {np.median(C[iu]):+.3f}  "
          f"(사분위 {np.percentile(C[iu], 25):+.3f} ~ {np.percentile(C[iu], 75):+.3f}, "
          f"최대 {C[iu].max():+.3f})")
    rel = np.median(list(half.values()))
    if rel > 0.3:
        print(f"\n  신뢰도 {rel:+.3f} 가 과제 사이 {np.median(C[iu]):+.3f} 보다 뚜렷이 높다 "
              "-> 방향이 실제로 과제마다 다르다")
    else:
        print(f"\n  과제 '안' 신뢰도조차 {rel:+.3f} 로 낮다 -> 추정이 잡음에 지배된다. "
              "'방향이 다르다' 고 결론지을 수 없다")

    # 공유 성분이 있는가: 평균 방향에 얼마나 실리는가
    mean_d = M.mean(0); mean_d /= np.linalg.norm(mean_d)
    print(f"\n  과제별 방향이 '공통 평균 방향' 과 이루는 코사인: "
          f"중앙 {np.median(M @ mean_d):+.3f}")
    ev = np.linalg.svd(M, compute_uv=False) ** 2
    print(f"  과제 방향 행렬의 상위 성분 설명 비율: "
          f"1위 {ev[0]/ev.sum():.3f}, 상위 3 {ev[:3].sum()/ev.sum():.3f}")

    # 과제 정체성이 특징 분산을 얼마나 먹는가
    gm = np.concatenate([X[id(r)] for r in rs]).mean(0)
    tm = {t: np.concatenate([X[id(r)] for r in rs if r.task_id == t]).mean(0) for t in tasks}
    nb = {t: sum(X[id(r)].shape[0] for r in rs if r.task_id == t) for t in tasks}
    between = sum(nb[t] * np.sum((tm[t] - gm) ** 2) for t in tasks)
    within = sum(np.sum((X[id(r)] - tm[r.task_id]) ** 2) for r in rs)
    print(f"\n  특징 분산 중 과제 사이 비중 {between/(between+within):.3f} "
          "(높을수록 과제 정체성이 표현을 지배)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="diag")
    ap.add_argument("--L", type=int, default=L_MAIN)
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    rs, id2g, ons = load()
    if args.stage == "diag":
        diag(rs, id2g, ons, args.L)
    else:
        methods(rs, id2g, ons, repeats=args.repeats, device=args.device, L=args.L)


_MAIN_GUARD = True


# ================================================================== 방법
def zstats(rolls):
    A = np.concatenate([r.hidden_states.numpy().astype(np.float32) for r in rolls])
    return A.mean(0), A.std(0) + 1e-6


def feats(r, mu, sd, kind, task_mu=None):
    x = (r.hidden_states.numpy().astype(np.float32) - mu) / sd
    if kind == "raw":
        return x
    if kind == "ep_center":
        return x - x[:1]
    if kind == "delta":
        prev = np.vstack([x[:1], x[:-1]])
        return np.concatenate([x, x - prev, x - x[:1]], 1)
    if kind == "task_center":
        return x - task_mu[r.task_id]
    raise ValueError(kind)


def task_means(rolls, mu, sd):
    out = {}
    for t in {r.task_id for r in rolls}:
        out[t] = np.concatenate([(r.hidden_states.numpy().astype(np.float32) - mu) / sd
                                 for r in rolls if r.task_id == t]).mean(0)
    return out


def task_dirs(rolls, ons, L, mu, sd, kind, task_mu=None):
    """학습 과제마다 '사건 전 실패 평균 - 성공 평균' 방향. 과제당 한 개씩."""
    D = []
    for t in sorted({r.task_id for r in rolls}):
        f, s = [], []
        for r in [x for x in rolls if x.task_id == t]:
            ks = pre_calls(r, ons, L)
            if not ks:
                continue
            v = feats(r, mu, sd, kind, task_mu)[ks].mean(0)
            (s if r.episode_success else f).append(v)
        if len(f) >= 3 and len(s) >= 3:
            d = np.mean(f, 0) - np.mean(s, 0)
            n = np.linalg.norm(d)
            if n > 1e-9:
                D.append(d / n)
    return np.stack(D) if D else None


def task_head_dirs(rolls, ons, L, mu, sd, kind, tmu, seed, device):
    """과제마다 선형 머리를 따로 학습하고 가중치 방향만 모은다.

    평균차 방향과 달리 머리는 잡음 축을 눌러 주므로(백색화에 가깝다) 분류 방향으로 더 낫다.
    과제 고유 성분은 평균을 내면서 상쇄되고 공유 성분만 남는다는 것이 진단의 예측이다."""
    D = []
    for t in sorted({r.task_id for r in rolls}):
        sub = [r for r in rolls if r.task_id == t]
        Xs, ys = [], []
        nf = ns = 0
        for r in sub:
            ks = pre_calls(r, ons, L)
            if not ks:
                continue
            Xs.append(feats(r, mu, sd, kind, tmu)[ks])
            ys.append(np.full(len(ks), 0.0 if r.episode_success else 1.0, np.float32))
            ns += r.episode_success; nf += not r.episode_success
        if nf < 3 or ns < 3:
            continue
        net = fit_linear(np.concatenate(Xs), np.concatenate(ys),
                         np.ones(sum(len(a) for a in ys), np.float32), 1.0, seed, device)
        w = net.weight.detach().cpu().numpy().ravel()
        n = np.linalg.norm(w)
        if n > 1e-9:
            D.append(w / n)
    return np.stack(D) if D else None


def fit_linear(X, y, w, wd, seed, device, epochs=300, lr=1e-2):
    import torch.nn as nn
    torch.manual_seed(seed)
    net = nn.Linear(X.shape[1], 1).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    xt = torch.from_numpy(X).float().to(device)
    yt = torch.from_numpy(y).float().to(device)[:, None]
    wt = torch.from_numpy(w).float().to(device)[:, None]
    npos = (yt * wt).sum().clamp(min=1.0); nneg = ((1 - yt) * wt).sum().clamp(min=1.0)
    cw = torch.where(yt > 0, 1.0 / npos, 1.0 / nneg) * wt
    for _ in range(epochs):
        opt.zero_grad()
        ls = torch.nn.functional.binary_cross_entropy_with_logits(net(xt), yt, reduction="none")
        ((ls * cw).sum() / cw.sum()).backward()
        opt.step()
    net.eval()
    return net


def build_scorer(tr, ons, method, L, seed, device):
    mu, sd = zstats(tr)
    kind = {"raw": "raw", "ep_center": "ep_center", "delta": "delta",
            "task_center": "task_center", "shared_dir": "raw",
            "shared_dir_ep": "ep_center", "shared_k3": "raw",
            "avg_head": "raw", "avg_head_ep": "ep_center", "avg_head_tc": "task_center"}[method]
    tmu = task_means(tr, mu, sd) if kind == "task_center" else None

    if method.startswith("avg_head"):
        D = task_head_dirs(tr, ons, L, mu, sd, kind, tmu, seed, device)
        d = D.mean(0); d /= np.linalg.norm(d)

        def score(rolls, test_tmu=None):
            return [feats(r, mu, sd, kind, test_tmu) @ d for r in rolls]
        return score, len(D)

    if method in ("shared_dir", "shared_dir_ep"):
        D = task_dirs(tr, ons, L, mu, sd, kind, tmu)
        d = D.mean(0); d /= np.linalg.norm(d)

        def score(rolls, test_tmu=None):
            return [feats(r, mu, sd, kind, test_tmu) @ d for r in rolls]
        return score, len(D)

    if method == "shared_k3":
        D = task_dirs(tr, ons, L, mu, sd, kind, tmu)
        U = np.linalg.svd(D, full_matrices=False)[2][:3]          # (3, dim)
        Xs, ys, ws = [], [], []
        for r in tr:
            ks = pre_calls(r, ons, L)
            if not ks:
                continue
            Xs.append(feats(r, mu, sd, kind, tmu)[ks] @ U.T)
            ys.append(np.full(len(ks), 0.0 if r.episode_success else 1.0, np.float32))
            ws.append(np.ones(len(ks), np.float32))
        net = fit_linear(np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws),
                         1.0, seed, device)

        def score(rolls, test_tmu=None):
            with torch.no_grad():
                return [net(torch.from_numpy(feats(r, mu, sd, kind, test_tmu) @ U.T)
                            .float().to(device))[:, 0].cpu().numpy() for r in rolls]
        return score, len(D)

    # 나머지: 현재 Ours 와 같은 목적함수 (실패 에피소드의 모든 호출이 양성)
    Xs, ys, ws = [], [], []
    for r in tr:
        x = feats(r, mu, sd, kind, tmu)
        Xs.append(x)
        ys.append(np.full(len(x), 0.0 if r.episode_success else 1.0, np.float32))
        ws.append(np.ones(len(x), np.float32))
    net = fit_linear(np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws),
                     1.0, seed, device)

    def score(rolls, test_tmu=None):
        with torch.no_grad():
            return [net(torch.from_numpy(feats(r, mu, sd, kind, test_tmu)).float().to(device))[:, 0]
                    .cpu().numpy() for r in rolls]
    return score, 0


METHODS = ("raw", "ep_center", "delta", "task_center", "shared_dir", "shared_dir_ep",
           "shared_k3", "avg_head", "avg_head_ep", "avg_head_tc")


KMIN = 1   # k=0 은 ep_center 계열에서 특징이 항상 0 이라 퇴화한다. 모든 방법에 동일 적용.


def pre_macro(rolls, sc, ons, L, kmax=KMAX):
    """사건 전 task-macro / pooled AUROC. 호출 k 를 맞춘다."""
    pk, mk = [], []
    for k in range(KMIN, kmax):
        pos, neg, pt, nt = [], [], [], []
        for r, s in zip(rolls, sc):
            if k >= len(s):
                continue
            if r.episode_success:
                neg.append(s[k]); nt.append(r.task_id)
            else:
                o = ons.get((r.task_id, r.episode_idx))
                if o is not None and o - 10 * k >= L:
                    pos.append(s[k]); pt.append(r.task_id)
        if len(pos) < 3 or len(neg) < 3:
            continue
        pos, neg, pt, nt = map(np.asarray, (pos, neg, pt, nt))
        pk.append(auroc(pos, neg))
        mk.append(np.nanmean([auroc(pos[pt == t], neg[nt == t]) for t in np.unique(pt)]))
    return (float(np.nanmean(pk)) if pk else np.nan,
            float(np.nanmean(mk)) if mk else np.nan)


def lead_at_far(tr_rolls, tr_sc, te_rolls, te_sc, ons, K=7, far=0.05):
    """임계값은 **학습 과제의 성공 에피소드** 창 안 최댓값에서. 평가는 보고용이지 최적화 대상이 아니다."""
    v = [s[:K].max() for r, s in zip(tr_rolls, tr_sc) if r.episode_success and len(s)]
    if not v:
        return np.nan, np.nan, np.nan
    thr = float(np.percentile(v, 100 * (1 - far)))
    leads, nf, hit, ns, fa = [], 0, 0, 0, 0
    for r, s in zip(te_rolls, te_sc):
        h = np.nonzero(s[:K] > thr)[0]
        if r.episode_success:
            ns += 1; fa += int(len(h) > 0); continue
        o = ons.get((r.task_id, r.episode_idx))
        if o is None:
            continue
        nf += 1
        if len(h) and 10 * h[0] < o:
            hit += 1; leads.append(o - 10 * int(h[0]))
    return (hit / nf if nf else np.nan,
            float(np.median(leads)) if leads else np.nan,
            fa / ns if ns else np.nan)


def methods(rs, id2g, ons, repeats=12, seed=0, device="cuda", L=L_MAIN):
    tasks = sorted({r.task_id for r in rs})
    rows = []
    for rep in range(repeats):
        rng = np.random.default_rng(3000 + rep)
        hold = set(rng.choice(tasks, 4, replace=False).tolist())
        tr = [r for r in rs if r.task_id not in hold]
        te = [r for r in rs if r.task_id in hold]
        for m in METHODS:
            try:
                score, nd = build_scorer(tr, ons, m, L, seed, device)
            except Exception as e:                      # 방향을 만들 과제가 모자란 경우
                rows.append(dict(rep=rep, method=m, err=str(e)[:60])); continue
            mu, sd = zstats(tr)
            ttmu = task_means(te, mu, sd) if m in ("task_center", "avg_head_tc") else None
            sc_te = score(te, ttmu)
            sc_tr = score(tr, task_means(tr, mu, sd)
                          if m in ("task_center", "avg_head_tc") else None)
            row = dict(rep=rep, method=m, n_dir=nd)
            for LL in (10, 20, 30):
                p, mm = pre_macro(te, sc_te, ons, LL)
                row[f"macro_L{LL}"] = mm; row[f"pooled_L{LL}"] = p
            rc, ld, fa = lead_at_far(tr, sc_tr, te, sc_te, ons)
            row.update(pre_recall=rc, lead_med=ld, far=fa)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results_early/pre_improve.csv", index=False)
    ok = df[df.get("err").isna()] if "err" in df else df
    g = ok.groupby("method")
    print(f"=== 무작위 4과제 홀드아웃 {repeats}회 (고정 홀드아웃 미사용) ===")
    print(f"  {'방법':<15s} {'macro L=10':>11s} {'L=20':>14s} {'L=30':>11s} "
          f"{'사건전recall':>12s} {'리드중앙':>9s} {'FAR':>7s}")
    base = ok[ok.method == "raw"].set_index("rep")
    from scipy import stats
    for m in METHODS:
        s = g.get_group(m).set_index("rep") if m in g.groups else None
        if s is None:
            continue
        d = (s.macro_L20 - base.macro_L20).dropna()
        w = int((d > 0).sum()); n = int((d != 0).sum())
        p = stats.binomtest(w, n, 0.5).pvalue if n else float("nan")
        star = " *" if (n and p < 0.05 and d.mean() > 0) else "  "
        print(f"  {m:<15s} {s.macro_L10.mean():11.4f} "
              f"{s.macro_L20.mean():.4f}±{s.macro_L20.std():.3f}{star} "
              f"{s.macro_L30.mean():11.4f} {s.pre_recall.mean():12.3f} "
              f"{s.lead_med.mean():9.1f} {s.far.mean():7.3f}"
              + (f"   vs raw {d.mean():+.4f} ({w}/{n}, p={p:.3f})" if m != "raw" else ""))



if __name__ == "__main__":
    main()
