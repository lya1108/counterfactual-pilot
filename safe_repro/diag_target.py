"""예측 타깃 진단: 기존 onset 조건이 '실패' 인가 '이상 징후' 인가. 학습·수집 없음."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "xattn_detector"))
import diagnose as D
from conditions import evaluate, CONDITIONS

DEB = 3

def bouts(s):
    """-> [(시작 idx, 길이)]  DEB 스텝 이상 이어진 구간만."""
    out, i, T = [], 0, len(s)
    while i < T:
        if s[i]:
            j = i
            while j < T and s[j]: j += 1
            if j - i >= DEB: out.append((i, j - i))
            i = j
        else: i += 1
    return out

def episode_events(e):
    z = np.load(e["npz"], allow_pickle=True)
    ep = {k: z[k] for k in z.files if k in ("step","eef","opening","joint_margin","wrist","obj_pos","obj_quat",
          "obj_touch","obj_support","obj_robot","goal","obj_quat0","object_names","goal_objects","goal_names")}
    series, _ = evaluate(ep)
    st = ep["step"]; ev = []
    for c, s in series.items():
        for n, (i, ln) in enumerate(bouts(s)):
            ev.append(dict(task=e["task"], init=e["init"], fail=int(not e["success"]), cond=c, nth=n + 1,
                           step=int(st[i]), dur=int(ln), to_end=bool(i + ln >= len(s)), n_steps=e["n_steps"]))
    return ev

def load(root):
    eps = D.index(root)
    ev = pd.DataFrame([x for e in eps for x in episode_events(e)])
    ep = pd.DataFrame([dict(task=e["task"], init=e["init"], fail=int(not e["success"]), n_steps=e["n_steps"]) for e in eps])
    return ep, ev

def macro_lift(ep, has):
    """과제 안에서 P(실패|사건) 과 P(실패|사건 없음). 두 군 모두 3개 이상인 과제만."""
    r = []
    m = ep.merge(has, on=["task", "init"], how="left").fillna({"has": 0})
    for t, g in m.groupby("task"):
        a, b = g[g.has == 1], g[g.has == 0]
        if len(a) >= 3 and len(b) >= 3 and 0 < g.fail.mean() < 1:
            r.append((a.fail.mean(), b.fail.mean()))
    return (np.mean([x for x, _ in r]), np.mean([y for _, y in r]), len(r)) if r else (np.nan, np.nan, 0)

if __name__ == "__main__":
    OUT = D.OUT
    for nm, root in (("stage2_A", D.DA), ("stage2_B", D.DB)):
        ep, ev = load(root); ev.to_csv(OUT / f"target_events_{nm}.csv", index=False)
        nS, nF = int((ep.fail == 0).sum()), int(ep.fail.sum())
        print(f"\n################ {nm}: 성공 {nS} / 실패 {nF}")
        first_any = ev.sort_values("step").groupby(["task", "init"]).first().reset_index()
        m = ep.merge(first_any[["task", "init", "cond", "step"]], on=["task", "init"], how="left")
        print(f"  조건이 하나라도 찍힌 에피소드: 성공 {m[m.fail==0].cond.notna().mean():.3f}  실패 {m[m.fail==1].cond.notna().mean():.3f}")
        print("\n  [1] 조건별 발생 (에피소드 단위)")
        rows = []
        for c in CONDITIONS:
            e1 = ev[(ev.cond == c) & (ev.nth == 1)]
            s, f = e1[e1.fail == 0], e1[e1.fail == 1]
            fc = m[m.cond == c]
            pa, pb, nt = macro_lift(ep, e1[["task", "init"]].assign(has=1))
            rows.append(dict(cond=c, 성공중=len(s) / nS, 실패중=len(f) / nF,
                             발생시_실패율=len(f) / max(1, len(e1)),
                             과제안_발생시=pa, 과제안_미발생시=pb, 과제수=nt,
                             첫사건인_성공=int((fc.fail == 0).sum()), 첫사건인_실패=int((fc.fail == 1).sum()),
                             시점_성공=s.step.median(), 시점_실패=f.step.median(),
                             지속_성공=s.dur.median(), 지속_실패=f.dur.median(),
                             끝까지_성공=s.to_end.mean(), 끝까지_실패=f.to_end.mean()))
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print(f"  전체 실패율 {nF/(nS+nF):.2f}")

        print("\n  [2] 최초 사건 이후: 복구(성공) 대 실패")
        mm = m.dropna(subset=["cond"])
        g = mm.groupby("fail").agg(n=("init", "size"), 최초시점=("step", "median")).rename(index={0: "복구", 1: "실패"})
        nb = ev.groupby(["task", "init"]).size().rename("nb").reset_index()
        nc = ev.groupby(["task", "init"]).cond.nunique().rename("nc").reset_index()
        x = mm.merge(nb).merge(nc); x["남은스텝"] = x.n_steps - x.step
        g["사건구간수"] = x.groupby("fail").nb.median().values
        g["조건종류수"] = x.groupby("fail").nc.median().values
        g["사건후_남은스텝"] = x.groupby("fail").남은스텝.median().values
        print(g.to_string(float_format=lambda v: f"{v:.1f}"))

        print("\n  [3] 온라인에서 정의 가능한 사건 후보 (그 시점까지의 상태만으로 판정)")
        cands = {}
        for c in CONDITIONS:
            e_ = ev[ev.cond == c]
            cands[f"{c} 첫 발생"] = e_[e_.nth == 1]
            cands[f"{c} 2번째 발생"] = e_[e_.nth == 2]
            for d in (10, 30):
                lg = e_[e_.dur >= d].sort_values("step").groupby(["task", "init"]).first().reset_index()
                lg = lg.assign(step=lg.step + d)       # d 스텝 지속된 것을 '알게 되는' 시점
                cands[f"{c} {d}스텝 지속"] = lg
        rows = []
        for name, e_ in cands.items():
            if len(e_) < 8: continue
            pa, pb, nt = macro_lift(ep, e_[["task", "init"]].drop_duplicates().assign(has=1))
            rows.append(dict(사건=name, n=len(e_), 발생시_실패율=e_.fail.mean(), 실패포착률=e_.fail.sum() / nF,
                             성공오염률=(e_.fail == 0).sum() / nS, 과제안_발생시=pa, 과제안_미발생시=pb, 과제수=nt,
                             시점중앙=e_.step.median(), ge30=(e_.step >= 30).mean()))
        c3 = pd.DataFrame(rows).sort_values("발생시_실패율", ascending=False)
        print(c3.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        c3.to_csv(OUT / f"target_candidates_{nm}.csv", index=False)
