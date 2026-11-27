"""사전 예측 신호 진단. 학습 없음, 수집 없음, 기존 파일 수정 없음.

묻는 것: **물리적 실패 20 스텝 전에 어떤 정보가 실제로 존재하는가.**

새 도구가 하나 있다. stage2_A 의 `StateLogger` 배열(eef, obj_pos, obj_quat, obj_touch, joint_margin,
opening, goal ...)은 지금까지 **onset 라벨을 만드는 데만** 썼고 예측 입력으로는 한 번도 쓰지 않았다.
이것을 호출 시점 이하로 잘라서 쓰면 '그 시점에 물리적으로 무엇이 달랐는가' 를 직접 잴 수 있다.

이 물리량은 시뮬레이터 특권 정보다. 실제 예측기의 입력으로는 쓸 수 없다. 여기서는 **측정 도구**로만
쓴다. 목적은 다음 두 경우를 가르는 것이다.

  (a) 특권 물리량으로도 사건 20 스텝 전이 안 갈린다  -> 그 시점에 실패가 아직 정해지지 않았다.
      정보가 없는 것이므로 특징을 더 넣어도 소용없다.
  (b) 특권 물리량으로는 갈리는데 latent 으로는 안 갈린다 -> 정보는 있는데 Ours 가 놓치고 있다.

누출 차단: 모든 물리량은 `call_step[k]` **이하** 인덱스만 본다. 미래 관측은 쓰지 않는다.
관측 이미지는 저장되어 있지 않다. 추정하지 않는다.

    python safe_repro/diagnose.py --stage compo    # 구성·평가가능성·편향
    python safe_repro/diagnose.py --stage phys     # 사건 전 물리 신호
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DA = HERE / "data/stage2_A"
DB = HERE / "data/stage2_B"
OUT = HERE / "results_diag"
KMIN, KMAX = 1, 8
LEADS = (50, 30, 20, 10)
FIXED_HOLDOUT = ("libero_goal/t2", "libero_object/t0", "libero_object/t6", "libero_spatial/t9")


def auroc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if len(p) < 3 or len(n) < 3:
        return np.nan
    r = pd.Series(np.concatenate([p, n])).rank().values
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def index(root):
    out = []
    for l in (root / "episodes.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        o = [v for v in r["condition_onset_step"].values() if v is not None]
        first = min(r["condition_onset_step"].items(),
                    key=lambda kv: (kv[1] is None, kv[1]))[0] if o else None
        out.append(dict(task=f"{r['suite']}/t{r['task']}", init=r["init"],
                        success=bool(r["success"]), onset=min(o) if o else None,
                        cond=first, n_calls=r["n_calls"], n_steps=r["n_steps"],
                        npz=root / r["npz"]))
    return out


# ---------------------------------------------------------------- 물리 특징

def quat_angle(q, q0):
    d = np.abs((q * q0).sum(-1)).clip(0, 1)
    return 2 * np.arccos(d)


def phys(e):
    """-> {이름: (T,)}  호출 k 의 값은 call_step[k] **이하** 정보만 쓴다."""
    z = np.load(e["npz"])
    cs = z["call_step"].astype(int)                 # (T,) 그 호출이 시작된 env 스텝
    st = z["step"].astype(int)                      # (S,) 1..n_steps
    pos = {s: i for i, s in enumerate(st)}
    idx = np.array([pos.get(max(s, st[0]), 0) for s in np.maximum(cs, st[0])])
    idxp = np.maximum(idx - 10, 0)                  # 10 스텝 전 (속도용)

    eef, op, jm = z["eef"], z["opening"], z["joint_margin"]
    opos, oq, oq0 = z["obj_pos"], z["obj_quat"], z["obj_quat0"]
    touch, sup, rob, goal = z["obj_touch"], z["obj_support"], z["obj_robot"], z["goal"]
    names = list(z["object_names"]); gobj = list(z["goal_objects"])
    gi = [names.index(g) for g in gobj if g in names] or list(range(len(names)))

    E, Ep = eef[idx], eef[idxp]
    P = opos[idx]                                    # (T,8,3)
    d_all = np.linalg.norm(P - E[:, None, :], axis=-1)
    tilt = quat_angle(oq[idx], oq0[None])            # (T,8)
    disp = np.linalg.norm(P - opos[0][None], axis=-1)

    return {
        "eef_z":        E[:, 2],
        "eef_speed":    np.linalg.norm(E - Ep, axis=-1),
        "opening":      op[idx],
        "open_rate":    op[idx] - op[idxp],
        "jm_min":       jm[idx].min(1),
        "dist_goal":    d_all[:, gi].min(1),
        "dist_any":     d_all.min(1),
        "approach":     (np.linalg.norm(opos[idxp][:, gi] - Ep[:, None, :], axis=-1).min(1)
                         - d_all[:, gi].min(1)),      # 양수면 목표에 접근 중
        "tilt_goal":    tilt[:, gi].max(1),
        "tilt_any":     tilt.max(1),
        "disp_goal":    disp[:, gi].max(1),
        "n_touch":      touch[idx].sum(1).astype(float),
        "holding":      rob[idx].any(1).astype(float),
        "n_support":    sup[idx].sum(1).astype(float),
        "goal_done":    goal[idx].sum(1).astype(float),
        "clock":        np.arange(len(cs), dtype=float),
        "ep_len":       np.full(len(cs), float(len(cs))),
    }


# ---------------------------------------------------------------- 사건 전 평가

def pre_rows(eps, F, key, L):
    rec = []
    for e in eps:
        v = F[(e["task"], e["init"])][key]
        for k in range(KMIN, min(KMAX, len(v))):
            if e["success"]:
                rec.append((e["task"], e["init"], k, v[k], 0))
            elif e["onset"] is not None and e["onset"] - 10 * k >= L:
                rec.append((e["task"], e["init"], k, v[k], 1))
    return pd.DataFrame(rec, columns=["task", "init", "k", "score", "y"])


def macro_k(d):
    a = []
    for k, g in d.groupby("k"):
        p, n = g[g.y == 1].score, g[g.y == 0].score
        if len(p) >= 3 and len(n) >= 3:
            a.append(auroc(p, n))
    return float(np.nanmean(a)) if a else np.nan


def per_task(d, n_boot=600, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for t, g in d.groupby("task"):
        pe, ne = g[g.y == 1].init.unique(), g[g.y == 0].init.unique()
        a = macro_k(g)
        if not np.isfinite(a) or len(pe) < 3 or len(ne) < 3:
            out.append(dict(task=t, auroc=a, lo=np.nan, hi=np.nan,
                            n_pos=len(pe), n_neg=len(ne))); continue
        grp = {i: gg for i, gg in g.groupby("init")}
        bs = [macro_k(pd.concat([grp[i] for i in list(rng.choice(pe, len(pe))) +
                                 list(rng.choice(ne, len(ne)))])) for _ in range(n_boot)]
        bs = np.asarray(bs, float)
        out.append(dict(task=t, auroc=a, lo=np.nanpercentile(bs, 2.5),
                        hi=np.nanpercentile(bs, 97.5), n_pos=len(pe), n_neg=len(ne)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 단계

def compo(eps):
    rows = []
    for t in sorted({e["task"] for e in eps}):
        g = [e for e in eps if e["task"] == t]
        f = [e for e in g if not e["success"]]
        s = [e for e in g if e["success"]]
        on = [e["onset"] for e in f if e["onset"] is not None]
        # L=20 에서 호출 k 마다 (양성>=3, 음성>=3) 을 만족하는 k 의 수
        nk = 0
        for k in range(KMIN, KMAX):
            p = sum(1 for e in f if e["onset"] is not None and e["n_calls"] > k and e["onset"] - 10 * k >= 20)
            n = sum(1 for e in s if e["n_calls"] > k)
            nk += int(p >= 3 and n >= 3)
        rows.append(dict(task=t, n=len(g), succ=len(s), fail=len(f), fail_onset=len(on),
                         fail_rate=len(f) / len(g),
                         onset_med=np.median(on) if on else np.nan,
                         len_succ=np.median([e["n_calls"] for e in s]) if s else np.nan,
                         len_fail=np.median([e["n_calls"] for e in f]) if f else np.nan,
                         evaluable_k=nk, holdout=t in FIXED_HOLDOUT))
    d = pd.DataFrame(rows)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\n  L=20 에서 AUROC 산출 가능한 과제: {(d.evaluable_k > 0).sum()}/{len(d)} "
          f"(그중 고정 홀드아웃 {(d[d.holdout].evaluable_k > 0).sum()}, "
          f"학습 과제 {(d[~d.holdout].evaluable_k > 0).sum()})")
    print(f"  과제별 실패율 범위 {d.fail_rate.min():.2f} ~ {d.fail_rate.max():.2f}  "
          f"(표준편차 {d.fail_rate.std():.2f})")
    # 과제 ID 만으로 얻는 pooled AUROC: 점수 = 그 과제의 실패율 (leave-one-out)
    sc, y = [], []
    for e in eps:
        g = [x for x in eps if x["task"] == e["task"] and x is not e]
        sc.append(np.mean([not x["success"] for x in g])); y.append(not e["success"])
    sc, y = np.array(sc), np.array(y)
    print(f"  과제 ID 만으로 (LOO 실패율) 에피소드 pooled AUROC: {auroc(sc[y], sc[~y]):.4f}   "
          f"<- pooled 지표가 과제 정체성만으로 얻는 값")
    cond = pd.Series([e["cond"] for e in eps if not e["success"] and e["cond"]]).value_counts()
    print("  첫 사건 조건:", dict(cond))
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "compo.csv", index=False)
    return d


def phys_stage(eps, n_boot=600):
    F = {(e["task"], e["init"]): phys(e) for e in eps}
    keys = list(next(iter(F.values())).keys())
    rows = []
    for key in keys:
        r = dict(feat=key)
        for L in LEADS:
            d = pre_rows(eps, F, key, L)
            pk = [auroc(g[g.y == 1].score, g[g.y == 0].score) for _, g in d.groupby("k")]
            r[f"pooled_L{L}"] = float(np.nanmean(pk))
            pt = [macro_k(g) for _, g in d.groupby("task")]
            pt = np.array([x for x in pt if np.isfinite(x)])
            r[f"macro_L{L}"] = float(pt.mean()) if len(pt) else np.nan
            if L == 20:
                r["n_task"] = len(pt)
                r["n_above"] = int((pt > 0.5).sum())
                # 방향을 과제마다 뒤집어도 되는 경우의 상한: 과제 안에서는 갈리는데 방향이 다른지
                r["macro_abs_L20"] = float(np.abs(pt - 0.5).mean() + 0.5) if len(pt) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    t["dev"] = (t.macro_L20 - 0.5).abs()
    t = t.sort_values("dev", ascending=False).drop(columns="dev")
    print("=== 사건 전 물리량의 단변량 AUROC (호출 k=1..7 맞춤, 학습 없음) ===")
    print("    macro = 과제별 AUROC 평균.  0.5 미만도 신호다 (방향만 반대).")
    print("    macro_abs = 과제마다 방향을 따로 잡았을 때. macro 와 벌어지면 '과제마다 방향이 다르다'.")
    cols = ["feat", "macro_L50", "macro_L30", "macro_L20", "macro_L10", "pooled_L20",
            "macro_abs_L20", "n_above", "n_task"]
    print(t[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / "phys_univariate.csv", index=False)
    # 가장 강한 것 셋의 과제별 표
    top = [k for k in t.feat if k not in ("clock", "ep_len")][:3]
    for key in top:
        d = per_task(pre_rows(eps, F, key, 20), n_boot)
        d["holdout"] = d.task.isin(FIXED_HOLDOUT)
        print(f"\n--- {key} 과제별 (L=20, 에피소드 부트스트랩 95% CI) ---")
        print(d.dropna(subset=["auroc"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        d.to_csv(OUT / f"phys_pertask_{key}.csv", index=False)
    return t, F


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="compo")
    ap.add_argument("--boot", type=int, default=600)
    a = ap.parse_args()
    eps = index(DA)
    if a.stage == "compo":
        compo(eps)
    elif a.stage == "phys":
        phys_stage(eps, a.boot)
