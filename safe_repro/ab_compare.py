"""latent(Ours, stage2_A) 과 행동 불확실성(stage2_B) 을 **동일한 사전 예측 프로토콜**로 비교한다.

공정성을 위해 지킨 것.
  * 홀드아웃 과제 조합이 양쪽에서 **같다**. pre_improve.methods 와 같은 난수열(3000+rep)로 뽑는다.
  * 지표 계산 경로가 같다. 호출 인덱스 맞춤 k=1..7, 실패는 사건이 L 이상 남은 호출만 양성.
  * 임계값은 양쪽 모두 학습 과제의 성공 에피소드에서만 정한다.
  * 고정 홀드아웃 4과제는 어디에도 쓰지 않는다.

공정하지 **않은** 부분(반드시 같이 보고할 것). stage2_A 와 stage2_B 는 같은 초기조건을 돌린 서로 다른
롤아웃이다. 모드 A 는 1샘플, 모드 B 는 10샘플을 배치로 디노이즈하므로 bf16 수준에서 갈라지고, 결과가
뒤집히는 에피소드가 생긴다. 따라서 두 단독 성능은 '같은 과제 집합의 다른 모집단' 비교이지 짝지은
비교가 아니다. 결합(fuse)은 결과가 일치하고 사건 시점까지 가까운 부분집합에서만 하고, 탐색적 결과로
본다. 제대로 된 결합은 한 롤아웃에서 은닉상태와 10샘플을 동시에 뜨는 수집(모드 C)이 있어야 한다.

    conda activate fasi
    python safe_repro/ab_compare.py --stage solo     # 단독 비교 (주 결과)
    python safe_repro/ab_compare.py --stage fuse     # 결합 (탐색)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np
import pandas as pd
import torch
from scipy import stats

import ab_uncert as AU
import pre_improve as PI

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_early"
L_MAIN = AU.L_MAIN
KEY = AU.PRIMARY


def id_to_name(id2g):
    """rollouts2 의 사전 방향이 판본마다 다르므로 키 타입을 보고 정한다."""
    k = next(iter(id2g))
    return dict(id2g) if isinstance(k, (int, np.integer)) else {v: k for k, v in id2g.items()}


def splits(tasks, repeats):
    """pre_improve.methods 와 **같은** 홀드아웃 조합을 재현한다."""
    for rep in range(repeats):
        rng = np.random.default_rng(3000 + rep)
        yield rep, set(rng.choice(tasks, 4, replace=False).tolist())


def unc_lead(tr_eps, te_eps, key=KEY, K=7, far=0.05):
    v = [e["m"][key][:K].max() for e in tr_eps if e["success"] and len(e["m"][key])]
    if not v:
        return np.nan, np.nan, np.nan
    thr = float(np.percentile(v, 100 * (1 - far)))
    leads, nf, hit, ns, fa = [], 0, 0, 0, 0
    for e in te_eps:
        h = np.nonzero(e["m"][key][:K] > thr)[0]
        if e["success"]:
            ns += 1; fa += int(len(h) > 0); continue
        if e["onset"] is None:
            continue
        nf += 1
        if len(h) and 10 * int(h[0]) < e["onset"]:
            hit += 1; leads.append(e["onset"] - 10 * int(h[0]))
    return (hit / nf if nf else np.nan,
            float(np.median(leads)) if leads else np.nan,
            fa / ns if ns else np.nan)


def solo(repeats=12, L=L_MAIN, seed=0, device="cuda"):
    rs, id2g, ons = PI.load()
    id2name = id_to_name(id2g)
    epsB = AU.build()
    bt = {e["task"] for e in epsB}
    tasks = sorted({r.task_id for r in rs})
    print(f"[A] {len(rs)} 롤아웃 / {len(tasks)}과제    [B] {len(epsB)} 에피소드 / {len(bt)}과제")

    rows = []
    for rep, hold in splits(tasks, repeats):
        names = {id2name[t] for t in hold}
        tr = [r for r in rs if r.task_id not in hold]
        te = [r for r in rs if r.task_id in hold]
        score, _ = PI.build_scorer(tr, ons, "raw", L, seed, device)
        sc_te, sc_tr = score(te), score(tr)
        lp, lm = PI.pre_macro(te, sc_te, ons, L)
        lrc, lld, lfa = PI.lead_at_far(tr, sc_tr, te, sc_te, ons)

        trB = [e for e in epsB if e["task"] not in names]
        teB = [e for e in epsB if e["task"] in names]
        up, um = (AU.macro_pooled(AU.pre_rows(teB, KEY, L)) if teB else (np.nan, np.nan))
        urc, uld, ufa = unc_lead(trB, teB) if teB and trB else (np.nan,) * 3
        rows.append(dict(rep=rep, holdout=",".join(sorted(names)),
                         lat_macro=lm, lat_pooled=lp, lat_recall=lrc, lat_lead=lld, lat_far=lfa,
                         unc_macro=um, unc_pooled=up, unc_recall=urc, unc_lead=uld, unc_far=ufa,
                         n_teB=len(teB)))
        print(f"  [{rep+1}/{repeats}] {','.join(sorted(names)):52s} "
              f"latent {lm:.3f}  불확실성 {um if np.isfinite(um) else float('nan'):.3f}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(OUT / "ab_compare_solo.csv", index=False)
    ok = d.dropna(subset=["lat_macro", "unc_macro"])
    print(f"\n=== 사전 예측 task-macro AUROC, 동일 홀드아웃 {len(ok)}회 (L={L}) ===")
    print(f"  latent (Ours, stage2_A)       {d.lat_macro.mean():.4f} ± {d.lat_macro.std():.4f}")
    print(f"  {KEY} (stage2_B)          {d.unc_macro.mean():.4f} ± {d.unc_macro.std():.4f}")
    if len(ok) >= 3:
        diff = ok.unc_macro - ok.lat_macro
        w = int((diff > 0).sum())
        print(f"  차이 {diff.mean():+.4f} ± {diff.std():.4f}   불확실성이 이긴 횟수 {w}/{len(ok)}   "
              f"부호검정 p={stats.binomtest(w, len(ok), 0.5).pvalue:.4f}")
        print(f"  (짝지은 검정이 아니다 -- 과제 조합만 같고 에피소드 모집단은 다르다)")
    print(f"\n  5% FAR 작동점:  latent recall {d.lat_recall.mean():.3f} 리드중앙 {d.lat_lead.mean():.1f} "
          f"실제FAR {d.lat_far.mean():.3f}")
    print(f"                  불확실성 recall {d.unc_recall.mean():.3f} 리드중앙 {d.unc_lead.mean():.1f} "
          f"실제FAR {d.unc_far.mean():.3f}")
    print(f"\n저장 -> {OUT/'ab_compare_solo.csv'}")
    return d


# ------------------------------------------------------------------ 결합 (탐색)

def paired(rs, id2g, ons, epsB, max_onset_gap=20):
    """A 와 B 가 결과도 같고 사건 시점도 가까운 에피소드만. 초기 구간 궤적이 같다고 볼 수 있는 집합."""
    id2name = id_to_name(id2g)
    B = {(e["task"], e["init"]): e for e in epsB}
    out, drop_lbl, drop_gap = [], 0, 0
    for r in rs:
        e = B.get((id2name[r.task_id], r.episode_idx))
        if e is None:
            continue
        if e["success"] != bool(r.episode_success):
            drop_lbl += 1; continue
        oa = ons.get((r.task_id, r.episode_idx))
        ob = e["onset"]
        if (oa is None) != (ob is None):
            drop_gap += 1; continue
        if oa is not None and abs(oa - ob) > max_onset_gap:
            drop_gap += 1; continue
        out.append((r, e))
    print(f"[짝] 겹침 {len(out)+drop_lbl+drop_gap} 중 사용 {len(out)}  "
          f"(결과 불일치 {drop_lbl}, 사건시점 {max_onset_gap}스텝 초과 {drop_gap})")
    return out


def fuse(repeats=12, L=L_MAIN, seed=0, device="cuda", gap=20, min_pairs=40):
    rs, id2g, ons = PI.load()
    id2name = id_to_name(id2g)
    epsB = AU.build()
    pairs = paired(rs, id2g, ons, epsB, gap)
    if len(pairs) < min_pairs:
        print("짝 지은 에피소드가 너무 적다. 결합은 보류한다.")
        return None
    tasks = sorted({r.task_id for r, _ in pairs})
    rows = []
    for rep, hold in splits(tasks, repeats):
        tr = [(r, e) for r, e in pairs if r.task_id not in hold]
        te = [(r, e) for r, e in pairs if r.task_id in hold]
        if not te or not tr:
            continue
        sc, _ = PI.build_scorer([r for r, _ in tr], ons, "raw", L, seed, device)
        lt = dict(zip([id(r) for r, _ in tr], sc([r for r, _ in tr])))
        le = dict(zip([id(r) for r, _ in te], sc([r for r, _ in te])))

        def mat(pp, lut):
            """-> (호출별 [latent, 불확실성], y, k, task). 두 수집의 호출 인덱스를 맞춘다."""
            X, y, kk, tt, who = [], [], [], [], []
            for r, e in pp:
                a, b = lut[id(r)], e["m"][KEY]
                T = min(len(a), len(b), AU.KMAX)
                for k in range(AU.KMIN, T):
                    if r.episode_success:
                        pass
                    else:
                        o = ons.get((r.task_id, r.episode_idx))
                        if o is None or o - 10 * k < L:
                            continue
                    X.append((a[k], b[k])); y.append(0 if r.episode_success else 1)
                    kk.append(k); tt.append(r.task_id); who.append(id(r))
            return (np.asarray(X, float), np.asarray(y), np.asarray(kk),
                    np.asarray(tt), np.asarray(who))

        Xtr, ytr, ktr, _, _ = mat(tr, lt)
        Xte, yte, kte, tte, _ = mat(te, le)
        if len(Xtr) < 30 or ytr.sum() < 5 or len(Xte) < 10:
            continue
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
        w = torch.zeros(2, requires_grad=True); b0 = torch.zeros(1, requires_grad=True)
        xt = torch.tensor(Ztr, dtype=torch.float32); yt = torch.tensor(ytr, dtype=torch.float32)
        pw = torch.tensor((len(ytr) - ytr.sum()) / max(1, ytr.sum()), dtype=torch.float32)
        opt = torch.optim.Adam([w, b0], lr=5e-2)
        for _ in range(400):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                xt @ w + b0, yt, pos_weight=pw)
            loss.backward(); opt.step()
        ww = w.detach().numpy()

        def mk(Z, col):
            return Z[:, col] if col is not None else Z @ ww
        r_ = dict(rep=rep, holdout=",".join(sorted(id2name[t] for t in hold)),
                  w_lat=float(ww[0]), w_unc=float(ww[1]), n_te=len(Xte))
        for nm, col in (("lat", 0), ("unc", 1), ("fuse", None)):
            r_[f"{nm}_macro"] = AU._macro_k(mk(Zte, col), yte, kte)
        rows.append(r_)
        print(f"  [{rep+1}] lat {r_['lat_macro']:.3f}  unc {r_['unc_macro']:.3f}  "
              f"fuse {r_['fuse_macro']:.3f}   w=({ww[0]:+.2f},{ww[1]:+.2f})", flush=True)

    d = pd.DataFrame(rows)
    if d.empty:
        print("결합 가능한 분할이 없었다."); return d
    d.to_csv(OUT / "ab_compare_fuse.csv", index=False)
    print(f"\n=== 짝지은 부분집합에서의 결합 (탐색적, |Δonset|<={gap}, {len(d)}회) ===")
    for nm in ("lat", "unc", "fuse"):
        print(f"  {nm:5s} task-macro {d[f'{nm}_macro'].mean():.4f} ± {d[f'{nm}_macro'].std():.4f}")
    df_ = (d.fuse_macro - d.unc_macro).dropna()
    if len(df_) >= 3:
        w = int((df_ > 0).sum())
        print(f"  결합 - 불확실성 {df_.mean():+.4f}  이긴 횟수 {w}/{len(df_)}  "
              f"p={stats.binomtest(w, len(df_), 0.5).pvalue:.4f}")
    print(f"\n저장 -> {OUT/'ab_compare_fuse.csv'}")
    return d


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="solo", choices=["solo", "fuse", "all"])
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--L", type=int, default=L_MAIN)
    ap.add_argument("--gap", type=int, default=20)
    ap.add_argument("--min-pairs", type=int, default=40)
    ap.add_argument("--device", default="cpu",
                    help="기본 cpu -- 수집이 GPU 를 쓰는 동안 방해하지 않는다")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.stage in ("solo", "all"):
        solo(a.repeats, a.L, device=a.device)
    if a.stage in ("fuse", "all"):
        fuse(a.repeats, a.L, device=a.device, gap=a.gap, min_pairs=a.min_pairs)


if __name__ == "__main__":
    cli()
