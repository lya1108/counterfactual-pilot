"""사건 이전(pre-onset) 실패 예측을 올리는 실험.

왜 이 지표인가. 지금 Head T(=Ours)의 전 구간 AUROC 0.94 는 대부분 '이상이 이미 보이는' 호출에서 나온다
(`event_test.py` 의 (B)(C) 참조: 사건 전 AUROC 는 k=3 에서 0.63, 경보의 94% 가 사건 이후). 연구 목표는
사전 예측이므로, 여기서는 **실패 에피소드의 조건 발생 호출 이전만** 양성으로 보고 그 구간의 판별력을 올린다.

지표 `pre_auroc` : 호출 k 의 점수만으로 '아직 사건이 안 일어난 실패(c0>k)' 와 '성공' 을 가르는 AUROC 를
k=0..K-1 에서 재고 평균한다. 같은 k 끼리만 비교하므로 길이/드리프트가 상쇄된다 -- clock 이 정확히 0.500 으로
나오는 것이 그 확인이고, 매 실행 sanity 로 찍는다. task-macro 를 선택 기준으로 쓴다(과제별 실패율이
42/50, 11/50, 11/50, 36/50 이라 pooled 는 과제 오프셋에 휘둘린다 -- SAFE 자신의 경고와 같은 이유).

선택 규율 : val_unseen 은 마지막에 고른 설정에 대해서만 읽는다. 다만 선택 기준으로 **val_seen 은 쓰지
않는다** -- val_seen 은 학습과 같은 과제라 과제 전이를 재지 못하고, 실제로 역상관이 나왔다(wd=1.0 이
val_seen pre_auroc 0.82 로 1위인데 val_unseen 에서는 0.55 로 꼴찌). 대신 **학습 과제 16개를 4겹으로
나눈 과제 단위 교차검증**으로 고른다: 각 겹에서 12개 과제로 학습하고 빠진 4개 과제에서 pre_auroc 를
재므로, 선택 기준 자체가 '처음 보는 과제로의 전이' 가 된다. 겹은 모든 설정에서 동일해 비교가 짝지어진다.

건드리는 축
  label   all        현재 Head T. 실패 에피소드의 모든 호출이 양성 (사건 이후 호출이 손실을 지배)
          pre        사건 이후 호출을 손실에서 제외 -- '사전 징후' 만 보게 강제
          preweight  사건 이후 호출의 가중치를 0.2 로
  wd      현재 1.0 은 1024차원 선형에 매우 강하다. 약한 조기 신호를 뭉갤 수 있어 함께 쓴다
  feat    SAFE 격자의 (agg_hori, agg_diff) 칸. denoise 축 First/Last 차이는 불확실성 대용이 된다
  ctx     delta: [x_k, x_k - x_{k-1}, x_k - x_0] -- LSTM 이 가진 시간 변화 정보를 선형 머리에 준다
  head    linear / mlp256

    conda activate fasi
    python safe_repro/improve_early.py --stage 1
    python safe_repro/improve_early.py --stage 2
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
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
SAFE_ROOT = Path.home() / "yuna/_ext/safe_official"
X = Path.home() / "yuna/xattn_detector"
for p in (HERE, SAFE_ROOT, X, X.parent / "safe_detector"):
    sys.path.insert(0, str(p))

import wandb  # noqa: E402

import rollouts2 as R2  # noqa: E402
import run as RUN  # noqa: E402
from failure_prob.data.utils import split_rollouts_by_seen_unseen  # noqa: E402
from failure_prob.utils.random import seed_everything  # noqa: E402

KMAX = 5           # pre_auroc 를 재는 호출 범위 0..KMAX-1
EPOCHS = 300       # fit_masked 와 같다
LR = 1e-2


# ------------------------------------------------------------------ 지표
def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) < 2 or len(neg) < 2:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().values
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def pre_auroc(rolls, scores, onset_call, kmax=KMAX):
    """-> (pooled, task_macro). 실패는 c0 > k 인 호출만, 성공은 살아있는 호출 전부."""
    per_k_pooled, per_k_macro = [], []
    for k in range(kmax):
        pos, neg, pt, nt = [], [], [], []
        for r, s in zip(rolls, scores):
            if k >= len(s):
                continue
            if r.episode_success:
                neg.append(s[k]); nt.append(r.task_id)
            else:
                c0 = onset_call.get((r.task_id, r.episode_idx))
                if c0 is not None and c0 > k:
                    pos.append(s[k]); pt.append(r.task_id)
        if len(pos) < 5 or len(neg) < 5:
            continue
        pos, neg, pt, nt = map(np.asarray, (pos, neg, pt, nt))
        per_k_pooled.append(auroc(pos, neg))
        ms = [auroc(pos[pt == t], neg[nt == t]) for t in np.unique(pt)]
        per_k_macro.append(np.nanmean(ms))
    if not per_k_pooled:
        return np.nan, np.nan
    return float(np.nanmean(per_k_pooled)), float(np.nanmean(per_k_macro))


# ------------------------------------------------------------------ 특징과 라벨
def features(r, ctx):
    x = r.hidden_states.numpy().astype(np.float32)          # (T, D)
    if ctx == "none":
        return x
    prev = np.vstack([x[:1], x[:-1]])
    if ctx == "delta":
        return np.concatenate([x, x - prev, x - x[:1]], 1)  # (T, 3D)
    prev2 = np.vstack([x[:1], x[:1], x[:-2]]) if len(x) > 2 else np.repeat(x[:1], len(x), 0)
    return np.concatenate([x, prev, prev2], 1)              # win3: (T, 3D)


def labels_weights(r, onset_call, scheme):
    """-> (y, w) 호출별. w=0 인 호출은 손실에서 빠진다."""
    T = r.hidden_states.shape[0]
    fail = not r.episode_success
    y = np.full(T, float(fail), np.float32)
    w = np.ones(T, np.float32)
    if fail and scheme != "all":
        c0 = onset_call.get((r.task_id, r.episode_idx))
        if c0 is not None:
            w[c0:] = 0.0 if scheme == "pre" else 0.2
    return y, w


# ------------------------------------------------------------------ 학습
class MLP(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.f(x)


def fit(X, y, w, head, wd, seed, device):
    """fit_masked 와 같은 목적함수: 학습분할 표준화 + 클래스 가중 BCE + Adam(wd) + 300 epoch 전배치."""
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = (nn.Linear(X.shape[1], 1) if head == "linear" else MLP(X.shape[1])).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=wd)
    xt = torch.from_numpy((X - mu) / sd).float().to(device)
    yt = torch.from_numpy(y).float().to(device)[:, None]
    wt = torch.from_numpy(w).float().to(device)[:, None]
    npos = (yt * wt).sum().clamp(min=1.0)
    nneg = ((1 - yt) * wt).sum().clamp(min=1.0)
    cw = torch.where(yt > 0, 1.0 / npos, 1.0 / nneg) * wt
    for _ in range(EPOCHS):
        opt.zero_grad()
        ls = nn.functional.binary_cross_entropy_with_logits(net(xt), yt, reduction="none")
        ((ls * cw).sum() / cw.sum()).backward()
        opt.step()
    net.eval()
    return net, mu, sd


def score_split(net, mu, sd, rolls, ctx, device):
    out = []
    with torch.no_grad():
        for r in rolls:
            x = (features(r, ctx) - mu) / sd
            out.append(net(torch.from_numpy(x).float().to(device))[:, 0].cpu().numpy())
    return out


# ------------------------------------------------------------------ 한 설정
def train_on(tr, onset_call, scheme, wd, ctx, head, seed, device):
    X = np.concatenate([features(r, ctx) for r in tr])
    yw = [labels_weights(r, onset_call, scheme) for r in tr]
    y = np.concatenate([a for a, _ in yw])
    w = np.concatenate([b for _, b in yw])
    keep = w > 0
    return fit(X[keep], y[keep], w[keep], head, wd, seed, device)


def evaluate(net, mu, sd, rolls, onset_call, ctx, device):
    s = score_split(net, mu, sd, rolls, ctx, device)
    p, m = pre_auroc(rolls, s, onset_call)
    return dict(pre_pooled=p, pre_macro=m,
                full=auroc([max(si) for r, si in zip(rolls, s) if not r.episode_success],
                           [max(si) for r, si in zip(rolls, s) if r.episode_success]))


def cv_score(seen_rolls, folds, onset_call, g, seed, device):
    """과제 단위 교차검증. 겹마다 빠진 과제들에서만 pre_auroc 를 잰다."""
    ps, ms = [], []
    for fold in folds:
        tr = [r for r in seen_rolls if r.task_id not in fold]
        te = [r for r in seen_rolls if r.task_id in fold]
        net, mu, sd = train_on(tr, onset_call, g["scheme"], g["wd"], g["ctx"], g["head"], seed, device)
        e = evaluate(net, mu, sd, te, onset_call, g["ctx"], device)
        ps.append(e["pre_pooled"]); ms.append(e["pre_macro"])
    return float(np.nanmean(ps)), float(np.nanmean(ms))


def onsets_for(root: Path, id2g):
    g2id = {v: k for k, v in id2g.items()}
    out = {}
    for line in (root / "episodes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        o = [v for v in r["condition_onset_step"].values() if v is not None]
        if o:
            out[(g2id[f"{r['suite']}/t{r['task']}"], r["init"])] = min(o) // 10
    return out


def get_data(cell, seed, device):
    """-> (seen_rolls, val_unseen_rolls, official_train, onset_call, folds)"""
    rs, id2g = R2.load_rollouts(RUN2_DATA, cell[0], cell[1], verbose=False)
    seed_everything(seed)
    dim = rs[0].hidden_states.shape[-1]
    cfg = RUN.make_cfg("indep", 1e-3, 1e-2, 1, dim, device_cuda=(device == "cuda"))
    seen, unseen = R2.seen_unseen_ids(id2g)
    splits = split_rollouts_by_seen_unseen(cfg, rs, seen, unseen)
    onset = onsets_for(RUN2_DATA, id2g)
    seen_rolls = splits["train"] + splits["val_seen"]
    # 겹은 설정과 seed 에 상관없이 고정 -- 모든 설정이 같은 겹에서 비교된다
    order = np.random.default_rng(0).permutation(sorted(seen))
    folds = [set(order[i::4].tolist()) for i in range(4)]
    return seen_rolls, splits["val_unseen"], splits["train"], onset, folds, id2g


RUN2_DATA = HERE / "data/stage2_A"


def clock_sanity(rolls, onset):
    s = [np.arange(r.hidden_states.shape[0], dtype=float) for r in rolls]
    return pre_auroc(rolls, s, onset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="cv", choices=["cv", "final", "diag"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(HERE / "results_early"))
    ap.add_argument("--quick", action="store_true", help="smoke: 격자를 크게 줄인다")
    args = ap.parse_args()
    wandb.init(mode="disabled")   # SAFE 의 base.train_epoch 이 wandb.log 를 부른다
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seeds))

    CELLS = [("Mean", "Mean"), ("Last", "Last"), ("Last", "First&Last"),
             ("First&Last", "First&Last"), ("First", "Last")]
    if args.stage == "cv":
        grid = [dict(cell=c, scheme=s, wd=w, ctx=x, head=h)
                for c in CELLS for s in ("all", "pre", "preweight")
                for w in (1.0, 0.1, 0.01) for x in ("none", "delta", "win3")
                for h in ("linear", "mlp256")]
        if args.quick:
            grid = [g for g in grid if g["cell"] == ("Mean", "Mean") and g["wd"] == 0.1
                    and g["ctx"] in ("none", "delta")]
        print(f"설정 {len(grid)} × seed {len(seeds)} × 겹 4 = {len(grid)*len(seeds)*4} 번 학습\n", flush=True)
        rows, cache = [], {}
        for g in grid:
            for seed in seeds:
                key = (g["cell"], seed)
                if key not in cache:
                    cache[key] = get_data(g["cell"], seed, args.device)
                seen_rolls, _, _, onset, folds, _ = cache[key]
                t0 = time.time()
                p, m = cv_score(seen_rolls, folds, onset, g, seed, args.device)
                rows.append(dict(cell=f"{g['cell'][0]}/{g['cell'][1]}", scheme=g["scheme"],
                                 wd=g["wd"], ctx=g["ctx"], head=g["head"], seed=seed,
                                 cv_pooled=p, cv_macro=m, sec=time.time() - t0))
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                  for k, v in rows[-1].items()}), flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out / "cv.csv", index=False)
        keys = ["cell", "scheme", "wd", "ctx", "head"]
        agg = df.groupby(keys)[["cv_macro", "cv_pooled"]].agg(["mean", "std"])
        agg.columns = ["_".join(c) for c in agg.columns]
        agg = agg.sort_values("cv_macro_mean", ascending=False)
        print("\n=== 과제 단위 교차검증 상위 15 (선택 기준 cv_macro) ===")
        print(agg.head(15).round(4).to_string())
        print("\n=== 하위 5 ===")
        print(agg.tail(5).round(4).to_string())
        b = dict(zip(keys, agg.index[0]))
        print(f"\n선택: {b}   cv_macro={agg.cv_macro_mean.iloc[0]:.4f}")
        (out / "best.json").write_text(json.dumps(b))
        return

    if args.stage == "diag":
        # 진단 전용: 교차검증 점수가 '처음 보는 과제' 성적을 예측하기는 하는가.
        # 여기서 나온 val_unseen 숫자로 설정을 고르지 않는다 -- 고르면 그 순간 val_unseen 이 오염된다.
        # 묻는 것은 하나뿐이다: cv_macro 와 unseen pre_macro 의 상관이 0 이면 탐색 자체가 무의미하다.
        grid = [dict(cell=c, scheme=s_, wd=w, ctx=x, head=h)
                for c in CELLS for s_ in ("all", "pre", "preweight")
                for w in (1.0, 0.1, 0.01) for x in ("none", "delta", "win3")
                for h in ("linear", "mlp256")]
        rows, cache = [], {}
        for g in grid:
            for seed in seeds:
                key = (g["cell"], seed)
                if key not in cache:
                    cache[key] = get_data(g["cell"], seed, args.device)
                _, vu, tr, onset, _, _ = cache[key]
                net, mu, sd = train_on(tr, onset, g["scheme"], g["wd"], g["ctx"],
                                       g["head"], seed, args.device)
                e = evaluate(net, mu, sd, vu, onset, g["ctx"], args.device)
                rows.append(dict(cell=f"{g['cell'][0]}/{g['cell'][1]}", scheme=g["scheme"],
                                 wd=g["wd"], ctx=g["ctx"], head=g["head"], seed=seed, **e))
        df = pd.DataFrame(rows)
        df.to_csv(out / "diag_unseen.csv", index=False)
        keys = ["cell", "scheme", "wd", "ctx", "head"]
        cv = pd.read_csv(out / "cv.csv").groupby(keys)[["cv_macro", "cv_pooled"]].mean()
        un = df.groupby(keys)[["pre_macro", "pre_pooled", "full"]].mean()
        j = cv.join(un, how="inner")
        print(f"\n설정 {len(j)}개에서 선택기준 타당성")
        for a in ("cv_macro", "cv_pooled"):
            for b_ in ("pre_macro", "pre_pooled"):
                print(f"  상관 {a} vs {b_} : Pearson {j[a].corr(j[b_]):+.3f}  "
                      f"Spearman {j[a].corr(j[b_], method='spearman'):+.3f}")
        print("\n=== val_unseen pre_macro 상위 10 (참고용, 선택 금지) ===")
        print(j.sort_values("pre_macro", ascending=False).head(10).round(4).to_string())
        base = ("Mean/Mean", "all", 1.0, "none", "linear")
        if base in j.index:
            print(f"\n기존 Head T 설정: {j.loc[base].round(4).to_dict()}")
        print(f"\ncv_macro 1위 설정의 실제 성적: "
              f"{j.loc[j.cv_macro.idxmax()].round(4).to_dict()}")
        return

    # ---- final: 고른 설정 + 기준선들을 공식 분할로 val_unseen 에서 한 번만 잰다
    best = json.loads((out / "best.json").read_text())
    bc = tuple(best["cell"].split("/"))
    CONFIGS = [("Ours (개선)", dict(cell=bc, scheme=best["scheme"], wd=best["wd"],
                                   ctx=best["ctx"], head=best["head"])),
               ("Ours (기존 Head T)", dict(cell=("Mean", "Mean"), scheme="all", wd=1.0,
                                           ctx="none", head="linear"))]
    rows = []
    for name, g in CONFIGS:
        for seed in seeds:
            _, vu, tr, onset, _, _ = get_data(g["cell"], seed, args.device)
            net, mu, sd = train_on(tr, onset, g["scheme"], g["wd"], g["ctx"], g["head"],
                                   seed, args.device)
            e = evaluate(net, mu, sd, vu, onset, g["ctx"], args.device)
            rows.append(dict(detector=name, seed=seed, **e))
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in rows[-1].items()}), flush=True)
    # SAFE 기준선: 선택은 공식 규율 그대로(val_seen pooled falert_early 평균 최대), 점수만 같은 지표로 다시 잰다
    gd = pd.DataFrame([json.loads(l) for l in open(HERE / "results2/grid.jsonl") if l.strip()])
    for label, model in (("SAFE-LSTM", "lstm"), ("SAFE-MLP", "indep")):
        gg = (gd[gd.model == model].groupby(["agg_hori", "agg_diff", "lr", "reg"])
              .early_seen.mean().reset_index())
        b = gg.loc[gg.early_seen.idxmax()]
        cell = (b.agg_hori, b.agg_diff)
        print(f"  {label}: {cell[0]}/{cell[1]} lr={b.lr:g} reg={b.reg:g}", flush=True)
        rs, id2g = R2.load_rollouts(RUN2_DATA, cell[0], cell[1], verbose=False)
        onset_b = onsets_for(RUN2_DATA, id2g)
        for seed in seeds:
            _, sp, sc, _, _ = RUN.run_once(rs, id2g, model, float(b.lr), float(b.reg),
                                           seed, None, args.device)
            pp, mm = pre_auroc(sp["val_unseen"], sc["val_unseen"], onset_b)
            full = auroc([max(si) for r, si in zip(sp["val_unseen"], sc["val_unseen"])
                          if not r.episode_success],
                         [max(si) for r, si in zip(sp["val_unseen"], sc["val_unseen"])
                          if r.episode_success])
            rows.append(dict(detector=label, seed=seed, pre_pooled=pp, pre_macro=mm, full=full))
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in rows[-1].items()}), flush=True)

    _, vu, _, onset, _, _ = get_data(("Mean", "Mean"), 0, args.device)
    cp, cm = clock_sanity(vu, onset)
    print(f"\n[검산] clock 의 pre_auroc = pooled {cp:.4f} / macro {cm:.4f}  (0.5 여야 정상)")
    df = pd.DataFrame(rows)
    df.to_csv(out / "final.csv", index=False)
    print("\n=== val_unseen, seed 평균 ± 표준편차 ===")
    print(df.groupby("detector")[["pre_macro", "pre_pooled", "full"]]
          .agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
