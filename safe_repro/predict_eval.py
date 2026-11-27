"""Failure PREDICTION 평가 -- 사후 감지와 분리된 지표 묶음.

이 프로젝트의 목표는 물리적 실패가 '일어나기 전, 아직 수정 가능한 시점' 에 위험을 알리는 것이다.
SAFE 의 falert_early 는 그 질문에 답하지 못한다: 창이 '가장 짧은 에피소드' 까지인데(metrics.py:192)
실패의 82% 는 그 창 안에서 이미 물리 이상이 일어난다. 그래서 다음 네 가지로 바꾼다.

  사건 이전 AUROC   호출 k 의 점수만으로 '사건이 아직 L 스텝 이상 남은 실패' vs '같은 k 의 성공'.
                   k 를 맞추므로 길이 드리프트가 상쇄된다 -- clock 이 정확히 0.500 이 되는 것이 검산.
  리드 L 층화       L ∈ {10,20,30,50}. 주의: L 이 커지면 모집단이 '사건이 늦게 난 실패' 로 바뀐다.
                   따라서 L 사이의 수치는 성능 저하 곡선이 아니다. 각 L 의 모집단 크기를 함께 읽어야 한다.
  사건 이전 recall  5% FAR 에서, 사건보다 먼저 울린 비율과 리드 분포.
  과제별            과제마다 실패율이 다르므로 pooled 와 task-macro 를 늘 함께 낸다.

진단용으로 상한도 같이 낸다: 홀드아웃 과제 '안에서' 에피소드 단위 CV. 같은 과제를 학습에 쓰므로
과제 전이 문제가 사라진다. 거기서도 낮으면 특징에 정보가 없는 것이고, 높으면 전이 문제다.
이 상한은 모델 선택에 쓰지 않는다.

    conda activate fasi
    python safe_repro/predict_eval.py
"""

import json  # noqa: E402
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/nuri/yuna/safe_repro")
sys.path.insert(0, "/home/nuri/yuna/xattn_detector")
import rollouts2 as R2  # noqa: E402
from improve_early import evaluate, train_on  # noqa: E402

DATA = "/home/nuri/yuna/safe_repro/data/stage2_A"
df = pd.read_csv("figures/curves_val_unseen.csv.gz")
ons = {}
for line in open("data/stage2_A/episodes.jsonl"):
    r = json.loads(line)
    o = [v for v in r["condition_onset_step"].values() if v is not None]
    if o:
        ons[(f"{r['suite']}/t{r['task']}", r["init"])] = min(o)

DETS = ["Head T (suf_mean)", "SAFE-LSTM", "SAFE-MLP", "clock (시계)"]
NM = {"Head T (suf_mean)": "Ours"}
E = {}
for d in DETS:
    for (t, i), g in df[df.detector == d].groupby(["task", "init"]):
        g = g.sort_values("call")
        E.setdefault(d, {})[(t, i)] = (g.score.values.astype(float), bool(g.success.iloc[0]),
                                       g.env_step.values, float(g.thr.iloc[0]))


def auroc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if len(p) < 3 or len(n) < 3:
        return np.nan
    r = pd.Series(np.concatenate([p, n])).rank().values
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


print("=== (1) 리드 L 스텝 이상 남았을 때의 AUROC (호출 k 맞춤, k=0..5 평균) ===")
print(f"  {'L':>4s} {'탐지기':<12s} {'pooled':>8s} {'task-macro':>11s} {'쓰인 양성(호출)':>14s}")
for L in (10, 20, 30, 50):
    for d in DETS:
        pk, mk, npos = [], [], 0
        for k in range(6):
            pos, neg, pt, nt = [], [], [], []
            for (t, i), (sc, suc, st, th) in E[d].items():
                if k >= len(sc):
                    continue
                if suc:
                    neg.append(sc[k]); nt.append(t)
                elif (t, i) in ons and ons[(t, i)] - k * 10 >= L:
                    pos.append(sc[k]); pt.append(t)
            if len(pos) < 3:
                continue
            npos += len(pos)
            pos, neg, pt, nt = map(np.asarray, (pos, neg, pt, nt))
            pk.append(auroc(pos, neg))
            mk.append(np.nanmean([auroc(pos[pt == t], neg[nt == t]) for t in np.unique(pt)]))
        print(f"  {L if d == DETS[0] else '':>4} {NM.get(d, d):<12s} {np.nanmean(pk):8.3f} "
              f"{np.nanmean(mk):11.3f} {npos:14d}")
    print()

print("=== (2) 5% FAR 에서 '사건 이전' 경보 ===")
for d in DETS:
    pre, tot, leads = 0, 0, []
    for (t, i), (sc, suc, st, th) in E[d].items():
        if suc or (t, i) not in ons:
            continue
        tot += 1
        h = np.nonzero(sc > th)[0]
        if len(h) and int(st[h[0]]) < ons[(t, i)]:
            pre += 1
            leads.append(ons[(t, i)] - int(st[h[0]]))
    ld = f"리드 중앙 {np.median(leads):.0f} 스텝 (최대 {max(leads)})" if leads else "--"
    print(f"  {NM.get(d, d):<12s} 사건 이전 recall {pre:2d}/{tot} = {pre/tot:.3f}   {ld}")

print("\n=== (3) 상한: 홀드아웃 4과제 안에서 에피소드 단위 5겹 CV (사건 이전 호출만 양성) ===")
print("    같은 과제를 학습에 쓴다. 과제 전이 문제를 없앤 '정보 존재 여부' 검사다.\n")
rs, id2g = R2.load_rollouts(DATA, "Mean", "Mean", verbose=False)
g2id = {v: k for k, v in id2g.items()}
onset_call = {(g2id[t], i): ons[(t, i)] // 10 for (t, i) in ons}
hold = {g2id[t] for t in ("libero_spatial/t9", "libero_object/t6",
                          "libero_object/t0", "libero_goal/t2")}
sub = [r for r in rs if r.task_id in hold]
rng = np.random.default_rng(0)
idx = rng.permutation(len(sub))
cfg = dict(scheme="pre", wd=1.0, ctx="none", head="linear")
for ctx in ("none", "delta"):
    sc_p, sc_m = [], []
    for f in range(5):
        te = [sub[j] for j in idx[f::5]]
        tr = [sub[j] for j in idx if j not in set(idx[f::5])]
        net, mu, sd = train_on(tr, onset_call, cfg["scheme"], cfg["wd"], ctx,
                               cfg["head"], 0, "cuda")
        e = evaluate(net, mu, sd, te, onset_call, ctx, "cuda")
        sc_p.append(e["pre_pooled"]); sc_m.append(e["pre_macro"])
    print(f"  ctx={ctx:6s} 사건 전 pooled {np.nanmean(sc_p):.3f} ± {np.nanstd(sc_p):.3f}   "
          f"task-macro {np.nanmean(sc_m):.3f} ± {np.nanstd(sc_m):.3f}")


# ------------------------------------------------------------------ (0) 예측 창의 크기
# 리드 L 로 예측하려면 사건이 L 스텝 뒤에 일어나야 한다. 그 모집단부터 세지 않으면 (1) 을 오독한다.
_cond = {}
for _line in open("data/stage2_A/episodes.jsonl"):
    _r = json.loads(_line)
    _o = {k: v for k, v in _r["condition_onset_step"].items() if v is not None}
    if _o:
        _cond[(f"{_r['suite']}/t{_r['task']}", _r["init"])] = min(_o, key=_o.get)
_withon = [k for k in E[DETS[0]] if not E[DETS[0]][k][1] and k in ons]

print("\n=== (0) 사건 발생 시점과 예측 창 ===")
print(f"  {'과제':<20s} {'n':>3s} {'25%':>5s} {'중앙':>5s} {'75%':>5s}  (env step)")
for _t in sorted({k[0] for k in _withon}):
    _v = np.array([ons[k] for k in _withon if k[0] == _t])
    _q = np.percentile(_v, [25, 50, 75])
    print(f"  {_t:<20s} {len(_v):3d} {_q[0]:5.0f} {_q[1]:5.0f} {_q[2]:5.0f}")
_v = np.array([ons[k] for k in _withon])
_q = np.percentile(_v, [25, 50, 75])
print(f"  {'전체':<20s} {len(_v):3d} {_q[0]:5.0f} {_q[1]:5.0f} {_q[2]:5.0f}")
print("\n  리드 L 예측이 '가능한' 실패 수:")
for _L in (10, 20, 30, 50, 80):
    _ok = [k for k in _withon if ons[k] >= _L + 10]
    print(f"    L={_L:3d}  {len(_ok):3d}/{len(_withon)} = {len(_ok) / len(_withon):.2f}")
print("\n  첫 조건 종류:")
for _c, _n in pd.Series([_cond[k] for k in _withon]).value_counts().items():
    print(f"    {_c:24s} {_n:3d}개  사건 시점 중앙 "
          f"{np.median([ons[k] for k in _withon if _cond[k] == _c]):.0f} 스텝")
