"""Stage2_B 행동 불확실성을 사전 예측(pre-event) 신호로 평가한다.

왜 이 경로인가. latent 쪽은 막혔다 -- 진단에서 과제 안 분할-반분 코사인 +0.906 에 비해 과제 사이는
+0.284 로, 방향이 '추정 잡음' 이 아니라 '정말 다르다' 는 것이 확인됐고, 정규화·시간변화·공유부분공간
7개 방법 중 무엇도 raw 를 이기지 못했다 (pre_improve.py). 사전 신호가 과제 기하에 묶인 절대 상태에
들어 있다는 뜻이므로, 과제에 맞출 방향 자체가 없는 **파라미터 없는** 측도가 필요하다.

행동 불확실성은 그 조건을 만족한다. 같은 관측에서 서로 다른 노이즈로 10번 디노이즈해 나온 행동 청크가
서로 얼마나 벌어지는지만 재므로 학습할 가중치가 없고, 따라서 과제 전이에서 잃을 것도 없다.

측도 5종 (sd 는 차원별 전역 표준편차, 라벨 미사용):
    std_first  s[:, 0, :].mean(1)          첫 스텝만
    std_exec   s[:, :10, :].mean((1,2))    실제 실행되는 10스텝
    std_chunk  s.mean((1,2))               청크 50스텝 전체
    std_grip   s[:, :10, 6].mean(1)        그리퍼 축만
    pair_dist  실행 구간 쌍별 L2 평균

평가는 latent 과 **동일한** 사전 예측 프로토콜이다. 호출 인덱스 k 를 성공/실패 사이에 맞추고(k=1..7),
실패는 사건이 L 스텝 이상 남은 호출만 양성으로 쓴다. 주 지표는 task-macro AUROC 와 리드 시간이다.
고정 홀드아웃 4과제는 어떤 선택에도 쓰지 않는다.

주의: 24 에피소드 예비검증에서 std_chunk 를 고른 것은 과제 2개짜리 증거였다. 여기 20과제 결과가
그 선택의 **검정**이다. 예비검증 수치(task-macro 0.721)를 성능으로 인용하면 안 된다.

    conda activate fasi
    python safe_repro/ab_uncert.py --stage desc      # 수집 현황과 구성
    python safe_repro/ab_uncert.py --stage main      # 측도 5종 x 리드 4종, 과제별 + CI
    python safe_repro/ab_uncert.py --stage rise      # 사건 전 차이인가 사건 반응인가
    python safe_repro/ab_uncert.py --stage lead      # 5% FAR 에서 리드 시간
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_B = HERE / "data/stage2_B"
OUT = HERE / "results_early"

KMIN, KMAX = 1, 8          # latent 쪽과 같은 창. k=0 은 모든 방법에서 제외한 그대로 둔다.
LEADS = (10, 20, 30, 50)
L_MAIN = 20
MEASURES = ("std_chunk", "std_exec", "pair_dist", "std_first", "std_grip")
PRIMARY = "std_chunk"      # 예비검증에서 사전 지정. 여기서는 바꾸지 않는다.
FIXED_HOLDOUT = ("libero_goal/t2", "libero_object/t0", "libero_object/t6", "libero_spatial/t9")


# ---------------------------------------------------------------- 적재

def episodes(root=DATA_B):
    """-> 에피소드 레코드 목록. success/onset 은 **모드 B 자신의** 롤아웃에서 온 것을 쓴다."""
    out = []
    for line in (root / "episodes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        try:                       # 수집이 도는 중에도 읽을 수 있게: 쓰이는 중인 마지막 줄은 건너뛴다
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        o = [v for v in r["condition_onset_step"].values() if v is not None]
        out.append(dict(task=f"{r['suite']}/t{r['task']}", init=r["init"], success=bool(r["success"]),
                        onset=(min(o) if o else None), n_calls=r["n_calls"], n_steps=r["n_steps"],
                        flipped=bool(r.get("flipped", False)), stage1=r.get("stage1_success"),
                        npz=root / r["npz"]))
    return out


def global_sd(eps, tasks=None):
    """차원별 전역 표준편차. 라벨을 쓰지 않는다. tasks 를 주면 그 과제들로만 적합한다."""
    acc = []
    for e in eps:
        if tasks is not None and e["task"] not in tasks:
            continue
        a = np.load(e["npz"])["actions_sampled"]      # (T,10,50,7)
        acc.append(a.reshape(-1, a.shape[-1]))
    v = np.concatenate(acc, 0)
    sd = v.std(0)
    return np.where(sd > 1e-8, sd, 1.0)


def measures(e, sd):
    """-> {측도: (T,) 호출별 스칼라}."""
    a = np.load(e["npz"])["actions_sampled"].astype(np.float64)   # (T,10,50,7)
    B = a / sd
    s = B.std(1)                                                  # (T,50,7)
    ex = B[:, :, :10, :]                                          # 실행 구간
    d = ex[:, :, None] - ex[:, None, :]                           # (T,10,10,10,7)
    n = ex.shape[1]
    iu = np.triu_indices(n, 1)
    pd_ = np.sqrt((d ** 2).sum((-1, -2)))[:, iu[0], iu[1]].mean(1)
    return {"std_first": s[:, 0, :].mean(1),
            "std_exec": s[:, :10, :].mean((1, 2)),
            "std_chunk": s.mean((1, 2)),
            "std_grip": s[:, :10, 6].mean(1),
            "pair_dist": pd_}


def build(root=DATA_B, sd_tasks=None, verbose=True):
    eps = episodes(root)
    sd = global_sd(eps, sd_tasks)
    for e in eps:
        e["m"] = measures(e, sd)
    if verbose:
        print(f"[적재] {len(eps)} 에피소드, 과제 {len({e['task'] for e in eps})}개, "
              f"실패 {sum(1 for e in eps if not e['success'])}, "
              f"뒤집힘 {sum(1 for e in eps if e['flipped'])}", flush=True)
    return eps


# ---------------------------------------------------------------- 지표

def auroc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if len(p) < 3 or len(n) < 3:
        return np.nan
    r = pd.Series(np.concatenate([p, n])).rank().values
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def pre_rows(eps, key, L, kmin=KMIN, kmax=KMAX):
    """-> DataFrame(task, init, k, score, y). 호출 인덱스를 맞춘 사건-이전 모집단."""
    rec = []
    for e in eps:
        v = e["m"][key]
        for k in range(kmin, min(kmax, len(v))):
            if e["success"]:
                rec.append((e["task"], e["init"], k, v[k], 0))
            elif e["onset"] is not None and e["onset"] - 10 * k >= L:
                rec.append((e["task"], e["init"], k, v[k], 1))
    return pd.DataFrame(rec, columns=["task", "init", "k", "score", "y"])


def macro_pooled(df):
    """호출 인덱스 k 별로 AUROC 를 내고 k 에 대해 평균한다 (latent 쪽과 동일)."""
    pk, mk = [], []
    for k, g in df.groupby("k"):
        p, n = g[g.y == 1], g[g.y == 0]
        if len(p) < 3 or len(n) < 3:
            continue
        pk.append(auroc(p.score, n.score))
        per = [auroc(p[p.task == t].score, n[n.task == t].score) for t in p.task.unique()]
        if np.isfinite(per).any():
            mk.append(np.nanmean(per))
    return (float(np.nanmean(pk)) if pk else np.nan,
            float(np.nanmean(mk)) if mk else np.nan)


def _macro_k(score, y, k, kmin=KMIN, kmax=KMAX):
    """호출 인덱스를 맞춘 AUROC 를 k 마다 내고 평균. 순수하게 k 에만 의존하는 성분은
    같은 k 안에서 상수가 되므로 기여하지 못한다 (시계 점수가 정확히 0.500 이 되는 바로 그 성질)."""
    a = []
    for kk in range(kmin, kmax):
        m = k == kk
        p, n = score[m & (y == 1)], score[m & (y == 0)]
        if len(p) >= 3 and len(n) >= 3:
            a.append(auroc(p, n))
    return float(np.nanmean(a)) if a else np.nan


def per_task(df, n_boot=1000, seed=0):
    """과제별 **호출 맞춤** AUROC + 에피소드 단위 부트스트랩 CI.

    k 를 섞어 모으면 안 된다. 측도가 k 에 따라 단조 상승하는데 양성(사건이 L 이상 남은 실패)은
    작은 k 에, 음성(성공)은 큰 k 까지 분포하므로, 섞으면 창 길이 혼동이 그대로 재발한다.
    재표본 단위는 호출이 아니라 **에피소드** 다 -- 한 에피소드의 호출들은 독립이 아니다.
    """
    rng = np.random.default_rng(seed)
    out = []
    for t, g in df.groupby("task"):
        pe = g[g.y == 1].init.unique()
        ne = g[g.y == 0].init.unique()
        a = _macro_k(g.score.values, g.y.values, g.k.values)
        if len(pe) < 3 or len(ne) < 3 or not np.isfinite(a):
            out.append(dict(task=t, auroc=a, lo=np.nan, hi=np.nan,
                            n_pos_ep=len(pe), n_neg_ep=len(ne), n_k=0))
            continue
        by = {i: (gg.score.values, gg.y.values, gg.k.values) for i, gg in g.groupby("init")}
        bs = []
        for _ in range(n_boot):
            pick = list(rng.choice(pe, len(pe))) + list(rng.choice(ne, len(ne)))
            sc = np.concatenate([by[i][0] for i in pick])
            yy = np.concatenate([by[i][1] for i in pick])
            kk = np.concatenate([by[i][2] for i in pick])
            bs.append(_macro_k(sc, yy, kk))
        bs = np.asarray(bs, float)
        nk = sum(1 for x in range(KMIN, KMAX)
                 if ((g.k == x) & (g.y == 1)).sum() >= 3 and ((g.k == x) & (g.y == 0)).sum() >= 3)
        out.append(dict(task=t, auroc=a, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5),
                        n_pos_ep=len(pe), n_neg_ep=len(ne), n_k=nk))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 단계

def sanity(eps):
    """프로토콜 무결성 점검. 호출 인덱스를 맞췄다면 **오직 k 에만** 의존하는 점수는 정확히 0.500 이
    나와야 한다. 창 길이·에피소드 길이 누수가 있으면 여기서 0.5 를 벗어난다."""
    print("\n=== 프로토콜 점검 (맞춤 인덱스면 시계는 정확히 0.500) ===")
    for name, fn in (("clock (k)", lambda e: np.arange(e["n_calls"], dtype=float)),
                     ("ep_len (상수)", lambda e: np.full(e["n_calls"], float(e["n_calls"])))):
        for e in eps:
            e["m"][name] = fn(e)
        p_, m_ = macro_pooled(pre_rows(eps, name, L_MAIN))
        flag = "OK" if (name.startswith("clock") and abs(m_ - 0.5) < 1e-9) else ""
        print(f"  {name:16s} pooled {p_:.4f}  task-macro {m_:.4f}  {flag}")
    print("  (ep_len 은 0.5 에서 벗어나는 게 정상이다. 길이 자체가 결과와 상관이 있기 때문이고,")
    print("   그래서 어떤 측도도 길이로 설명되지 않는다는 것을 시계 0.500 으로 따로 확인한다.)")


def desc(eps):
    rows = []
    for t in sorted({e["task"] for e in eps}):
        g = [e for e in eps if e["task"] == t]
        f = [e for e in g if not e["success"]]
        on = [e["onset"] for e in f if e["onset"] is not None]
        rows.append(dict(task=t, n=len(g), fail=len(f), onset_있음=len(on), flip=sum(e["flipped"] for e in g),
                         onset중앙=(int(np.median(on)) if on else None),
                         사전가능_L20=sum(1 for e in f if e["onset"] is not None and e["onset"] - 10 * KMIN >= 20)))
    d = pd.DataFrame(rows)
    print(d.to_string(index=False))
    print(f"\n  합계 {d.n.sum()} ep, 실패 {d.fail.sum()}, 뒤집힘 {d.flip.sum()} "
          f"({100*d.flip.sum()/max(1,d.n.sum()):.1f}%)")
    for L in LEADS:
        n = sum(1 for e in eps if not e["success"] and e["onset"] is not None and e["onset"] - 10 * KMIN >= L)
        print(f"  리드 L={L:<3d} 사용 가능한 실패 {n}")
    return d


def main_table(eps, n_boot=1000):
    rows = []
    for key in MEASURES:
        r = dict(measure=key)
        for L in LEADS:
            p, m = macro_pooled(pre_rows(eps, key, L))
            r[f"pooled_L{L}"], r[f"macro_L{L}"] = p, m
        rows.append(r)
    tab = pd.DataFrame(rows).sort_values(f"macro_L{L_MAIN}", ascending=False)
    print(f"\n=== 사전 예측 AUROC (호출 k={KMIN}..{KMAX-1} 맞춤, 전체 {len({e['task'] for e in eps})}과제) ===")
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n=== {PRIMARY} 과제별 (L={L_MAIN}, 에피소드 단위 부트스트랩 95% CI) ===")
    pt = per_task(pre_rows(eps, PRIMARY, L_MAIN), n_boot=n_boot)
    pt["고정홀드아웃"] = pt.task.isin(FIXED_HOLDOUT)
    print(pt.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    ok = pt.auroc.notna()
    print(f"\n  task-macro {pt.auroc[ok].mean():.4f}  (산출 가능한 과제 {ok.sum()}/{len(pt)})")
    print(f"  0.5 초과 과제 {int((pt.auroc[ok] > 0.5).sum())}/{int(ok.sum())}, "
          f"CI 가 0.5 를 넘는 과제 {int((pt.lo[ok] > 0.5).sum())}")
    tr = pt[ok & ~pt.고정홀드아웃]
    print(f"  학습 16과제만 task-macro {tr.auroc.mean():.4f}   "
          f"고정 홀드아웃 {pt[ok & pt.고정홀드아웃].auroc.mean():.4f} (최종 평가용, 선택 미사용)")
    OUT.mkdir(exist_ok=True)
    tab.to_csv(OUT / "ab_uncert_main.csv", index=False)
    pt.to_csv(OUT / "ab_uncert_pertask.csv", index=False)
    print(f"\n저장 -> {OUT/'ab_uncert_main.csv'}, {OUT/'ab_uncert_pertask.csv'}")
    return tab, pt


def rise(eps, pre=(-3, -1), post=(1, 3)):
    """사건 전후 상승폭. 사전 분리는 큰데 상승은 작으면 '반응' 이 아니라 '이미 벌어져 있던 차이' 다."""
    print(f"\n=== 사건 정렬 상승폭 (에피소드 z, 호출 {pre[0]}..{pre[1]} -> +{post[0]}..+{post[1]}) ===")
    rows = []
    for key in MEASURES:
        d = []
        for e in eps:
            if e["success"] or e["onset"] is None:
                continue
            v = e["m"][key]
            if len(v) < 6:
                continue
            z = (v - v.mean()) / (v.std() + 1e-9)
            c0 = int(round(e["onset"] / 10))
            a = [z[c0 + i] for i in range(pre[0], pre[1] + 1) if 0 <= c0 + i < len(z)]
            b = [z[c0 + i] for i in range(post[0], post[1] + 1) if 0 <= c0 + i < len(z)]
            if a and b:
                d.append(np.mean(b) - np.mean(a))
        _, m = macro_pooled(pre_rows(eps, key, L_MAIN))
        rows.append(dict(measure=key, n=len(d), 상승=float(np.mean(d)) if d else np.nan,
                         사전macro=m))
    r = pd.DataFrame(rows).sort_values("사전macro", ascending=False)
    print(r.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    r.to_csv(OUT / "ab_uncert_rise.csv", index=False)
    return r


def lead(eps, key=PRIMARY, far=0.05, K=7, repeats=12, seed=0):
    """임계값은 **학습 과제의 성공 에피소드** 창 최댓값에서만. 홀드아웃 라벨/사건시점 미사용."""
    rng = np.random.default_rng(seed)
    tasks = sorted({e["task"] for e in eps})
    nho = min(4, max(1, len(tasks) - 1))
    rows = []
    for rep in range(repeats):
        ho = set(rng.choice(tasks, nho, replace=False))
        tr = [e for e in eps if e["task"] not in ho]
        te = [e for e in eps if e["task"] in ho]
        v = [e["m"][key][:K].max() for e in tr if e["success"] and len(e["m"][key])]
        if not v:
            continue
        thr = float(np.percentile(v, 100 * (1 - far)))
        leads, nf, hit, ns, fa = [], 0, 0, 0, 0
        for e in te:
            s = e["m"][key][:K]
            h = np.nonzero(s > thr)[0]
            if e["success"]:
                ns += 1; fa += int(len(h) > 0); continue
            if e["onset"] is None:
                continue
            nf += 1
            if len(h) and 10 * int(h[0]) < e["onset"]:
                hit += 1; leads.append(e["onset"] - 10 * int(h[0]))
        _, m = macro_pooled(pre_rows(te, key, L_MAIN))
        rows.append(dict(rep=rep, holdout=",".join(sorted(ho)), thr=thr, macro=m,
                         사전recall=hit / nf if nf else np.nan,
                         리드중앙=float(np.median(leads)) if leads else np.nan,
                         리드최대=float(np.max(leads)) if leads else np.nan,
                         실제FAR=fa / ns if ns else np.nan, n_fail=nf, n_succ=ns))
    d = pd.DataFrame(rows)
    print(f"\n=== {key}: 무작위 4과제 홀드아웃 {len(d)}회, 명목 FAR {far} (임계값은 학습 과제 성공만으로) ===")
    print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n  사전 recall {d.사전recall.mean():.3f} ± {d.사전recall.std():.3f}   "
          f"리드중앙 {d.리드중앙.mean():.1f} 스텝   실제 FAR {d.실제FAR.mean():.3f}   "
          f"task-macro {d.macro.mean():.4f} ± {d.macro.std():.4f}")
    d.to_csv(OUT / "ab_uncert_lead.csv", index=False)
    return d


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="desc",
                    choices=["desc", "sanity", "main", "rise", "lead", "all"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--sd-train-only", action="store_true",
                    help="차원별 sd 를 학습 16과제로만 적합 (고정 홀드아웃 최종평가용)")
    a = ap.parse_args()
    sd_tasks = None
    if a.sd_train_only:
        sd_tasks = {t for t in {e["task"] for e in episodes()} if t not in FIXED_HOLDOUT}
    eps = build(sd_tasks=sd_tasks)
    if a.stage in ("desc", "all"):
        desc(eps)
    if a.stage in ("sanity", "all"):
        sanity(eps)
    if a.stage in ("main", "all"):
        main_table(eps, n_boot=a.boot)
    if a.stage in ("rise", "all"):
        rise(eps)
    if a.stage in ("lead", "all"):
        lead(eps, repeats=a.repeats)


if __name__ == "__main__":
    cli()
