"""과제 단계 기준 사전 신호 진단 (학습 없음, 수집 없음).

호출 인덱스 k 가 아니라 **작업 단계**로 맞춘다. 기준점(anchor)은 실행 중 알 수 있는 정보로만 정한다.
  plan  : 정책이 낸 50 스텝 청크 안에 '그리퍼 닫기' 명령이 처음 나타난 호출   (가장 이르다)
  exec  : 실제 실행되는 앞 10 스텝에 닫기 명령이 처음 들어간 호출
성공/실패 모두 같은 규칙으로 잡는다. 결과나 onset 은 정렬에 쓰지 않는다.
특징은 전부 anchor 호출의 call_step **이하** 상태와 그 호출의 청크에서만 만든다.
양성 = 실패 에피소드 중 onset - anchor_step >= L (모집단 정의에만 onset 을 쓴다).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import diagnose as D

OUT = D.OUT
LEADS = (20, 10, 30, 50)


def anchor_feats(e, kind):
    z = np.load(e["npz"])
    act = z["actions"]                               # (T,50,7) 환경 단위, 6번 축 +면 닫기
    g = act[:, :, 6] > 0
    hit = g[:, :10].any(1) if kind == "exec" else g.any(1)
    ks = np.nonzero(hit)[0]
    if not len(ks):
        return None
    k = int(ks[0]); cs = int(z["call_step"][k])
    st = z["step"]; i = min(max(np.searchsorted(st, cs), 0), len(st) - 1) if cs > 0 else 0
    ip = max(i - 10, 0)
    eef, opos = z["eef"], z["obj_pos"]
    names = list(z["object_names"]); gobj = [n for n in z["goal_objects"] if n in names]
    E = eef[i]; d = np.linalg.norm(opos[i] - E, axis=-1)
    gi = [names.index(n) for n in gobj] or list(range(len(names)))
    tgt = gi[int(np.argmin(d[gi]))]
    rel = opos[i][tgt] - E
    vel = E - eef[ip]
    sp = np.linalg.norm(vel)
    t_close = int(np.argmax(g[k]))                   # 청크 안에서 닫기까지 남은 스텝
    trav = np.linalg.norm(act[k, :max(t_close, 1), :3].sum(0))
    return dict(k=k, step=cs,
                dist=float(np.linalg.norm(rel)), horiz=float(np.linalg.norm(rel[:2])),
                dz=float(rel[2]),                    # 물체 - 손끝. 음수면 손끝이 물체보다 위
                approach_cos=float(vel @ rel / (sp * np.linalg.norm(rel) + 1e-9)) if sp > 1e-6 else 0.0,
                speed=float(sp), vz=float(vel[2]),
                opening=float(z["opening"][i]),
                close_delay=float(t_close), plan_travel=float(trav),
                nearest_is_goal=float(int(np.argmin(d)) in gi),
                jm_min=float(z["joint_margin"][i].min()),
                anchor_k=float(k))


FEATS = ("dist", "horiz", "dz", "approach_cos", "speed", "vz", "opening", "close_delay",
         "plan_travel", "nearest_is_goal", "jm_min", "anchor_k")


def table(eps, kind, only_c1):
    rows = []
    for e in eps:
        f = anchor_feats(e, kind)
        if f is None:
            continue
        if not e["success"] and only_c1 and e["cond"] != "C1_grasp_empty_close":
            continue
        rows.append(dict(task=e["task"], init=e["init"], y=int(not e["success"]),
                         lead=(e["onset"] - f["step"]) if (not e["success"] and e["onset"] is not None) else np.nan,
                         cond=e["cond"], **f))
    return pd.DataFrame(rows)


def boot_auc(p, n, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    a = D.auroc(p, n)
    bs = [D.auroc(rng.choice(p, len(p)), rng.choice(n, len(n))) for _ in range(B)]
    return a, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def analyze(t, L, label, verbose=True):
    pop = t[(t.y == 0) | (t.lead >= L)]
    res = []
    for feat in FEATS:
        for task, g in pop.groupby("task"):
            p, n = g[g.y == 1][feat].values, g[g.y == 0][feat].values
            if len(p) < 3 or len(n) < 3:
                continue
            a, lo, hi = boot_auc(p, n)
            res.append(dict(feat=feat, task=task, auroc=a, lo=lo, hi=hi, n_pos=len(p), n_neg=len(n)))
    r = pd.DataFrame(res)
    if r.empty:
        print(f"[{label} L={L}] 산출 가능한 과제 없음"); return r, None
    s = r.groupby("feat").agg(macro=("auroc", "mean"),
                              macro_abs=("auroc", lambda x: (x - 0.5).abs().mean() + 0.5),
                              n_task=("auroc", "size"),
                              n_hi=("lo", lambda x: int((x > 0.5).sum())),
                              n_lo=("hi", lambda x: int((x < 0.5).sum()))).reset_index()
    s["dev"] = (s.macro - 0.5).abs()
    s = s.sort_values("dev", ascending=False).drop(columns="dev")
    if verbose:
        print(f"\n=== {label}, L={L}: 과제 {r.task.nunique()}개, 양성 {int((pop.y==1).sum())} / 음성 {int((pop.y==0).sum())} ===")
        print("  n_hi/n_lo = CI 전체가 0.5 위/아래인 과제 수. 둘 다 있으면 과제마다 방향이 반대다.")
        print(s.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return r, s


if __name__ == "__main__":
    eps = D.index(D.DA)
    OUT.mkdir(exist_ok=True)
    for kind in ("plan", "exec"):
        t = table(eps, kind, only_c1=False)
        f = t[t.y == 1]
        print(f"\n######## anchor={kind}: anchor 잡힌 에피소드 {len(t)}/{len(eps)}")
        print(f"  anchor 호출 인덱스 중앙: 성공 {t[t.y==0].k.median():.0f}  실패 {f.k.median():.0f}")
        ld = f.lead.dropna()
        print(f"  실패의 (onset - anchor) 중앙 {ld.median():.0f} 스텝;  "
              + "  ".join(f">={L}: {int((ld>=L).sum())}/{len(ld)}" for L in (10, 20, 30, 50)))
        c1 = f[f.cond == "C1_grasp_empty_close"].lead.dropna()
        print(f"  그중 빈손 파지가 첫 사건인 실패 {len(c1)}:  "
              + "  ".join(f">={L}: {int((c1>=L).sum())}" for L in (10, 20, 30, 50)))
        t.to_csv(OUT / f"phase_{kind}.csv", index=False)
    for kind in ("plan", "exec"):
        for only in (True, False):
            t = table(eps, kind, only)
            lab = f"anchor={kind}, {'빈손 파지 실패만' if only else '모든 실패'}"
            r, s = analyze(t, 20, lab)
            if not r.empty:
                r.to_csv(OUT / f"phase_{kind}_{'c1' if only else 'all'}_L20_pertask.csv", index=False)
