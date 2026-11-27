"""실패 유형 라벨 정리와 사전 예측 가능성 진단. 학습·수집 없음. 최종 라벨은 에피소드 종료 결과 그대로."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnose as D

OUT = D.OUT
# (이름, 조건, 판정 규칙) -- 전부 그 시점까지의 상태만으로 판정된다. t = 판정되는 env 스텝.
EVENT_TYPES = (("빈손닫힘_첫발생", "C1_grasp_empty_close", ("nth", 1)),
               ("빈손닫힘_30지속", "C1_grasp_empty_close", ("dur", 30)),
               ("빈손닫힘_3회이상", "C1_grasp_empty_close", ("nth", 3)),
               ("물체기울어짐_10지속", "C4_object_tipped", ("dur", 10)),
               ("관절한계_첫발생", "C6_joint_limit", ("nth", 1)),
               ("관절한계_2회", "C6_joint_limit", ("nth", 2)),
               ("비목표접촉_10지속", "C3_nontarget_contact", ("dur", 10)))


def typed_events(ev):
    out = []
    for name, cond, (kind, v) in EVENT_TYPES:
        e = ev[ev.cond == cond]
        if kind == "nth":
            e = e[e.nth == v].assign(t=lambda x: x.step + 3)
        else:
            e = e[e.dur >= v].sort_values("step").groupby(["task", "init"]).first().reset_index().assign(t=lambda x: x.step + v)
        out.append(e[["task", "init", "t"]].assign(type=name))
    return pd.concat(out)


def progress(e):
    """파지 진행 단계 (StateLogger 의 접촉/지지/목표 술어로). 결과 라벨은 쓰지 않는다."""
    z = np.load(e["npz"], allow_pickle=True)
    names = [str(x) for x in z["object_names"]]; gi = [names.index(str(g)) for g in z["goal_objects"] if str(g) in names]
    held = z["obj_touch"] & ~z["obj_support"]
    st = z["step"]; rows = []
    hg = held[:, gi].any(1) if gi else held.any(1)
    run = np.convolve(hg.astype(int), np.ones(3, int), "valid") == 3
    first_hold = int(st[np.argmax(run)]) if run.any() else None
    lost = None
    if first_hold is not None:
        i0 = int(np.argmax(run)); later = ~hg[i0:]
        r2 = np.convolve(later.astype(int), np.ones(10, int), "valid") == 10     # 10 스텝 연속 놓침
        if r2.any(): lost = int(st[i0 + int(np.argmax(r2))]) + 10
    goal = z["goal"]
    return dict(task=e["task"], init=e["init"], fail=int(not e["success"]), n_steps=e["n_steps"],
                first_hold=first_hold, lost=lost, hold_end=bool(hg[-5:].any()),
                goal_end=int(goal[-1].sum()), n_goal=goal.shape[1], goal_ever=int(goal.any(0).sum()))


def run(nm, root):
    eps = D.index(root)
    ev = pd.read_csv(OUT / f"target_events_{nm}.csv")
    te = typed_events(ev)
    pg = pd.DataFrame([progress(e) for e in eps])
    # 진행 단계 유형 (서로 배타적)
    def stage(r):
        if r.first_hold is None or pd.isna(r.first_hold): return "목표물_한번도_못잡음"
        if r.lost is not None and not pd.isna(r.lost) and not r.hold_end: return "잡았다가_놓침"
        return "잡은채_미완료" if r.fail else "잡음"
    pg["stage"] = pg.apply(stage, axis=1)
    pg.to_csv(OUT / f"types_progress_{nm}.csv", index=False); te.to_csv(OUT / f"types_events_{nm}.csv", index=False)
    nF, nS = int(pg.fail.sum()), int((pg.fail == 0).sum())
    print(f"\n################ {nm}: 실패 {nF} / 성공 {nS}")
    print("[A] 관측된 사건 유형 (중복 허용). 발생시_실패율이 전체 실패율과 비슷하면 징후도 아니다.")
    rows = []
    for name, _, _ in EVENT_TYPES:
        e = te[te.type == name].merge(pg[["task", "init", "fail", "n_steps"]])
        f = e[e.fail == 1]
        # 과제 안 비교
        m = pg.merge(e[["task", "init"]].assign(has=1), how="left").fillna({"has": 0}); w = []
        for t, g in m.groupby("task"):
            a, b = g[g.has == 1], g[g.has == 0]
            if len(a) >= 3 and len(b) >= 3: w.append(a.fail.mean() - b.fail.mean())
        rows.append(dict(유형=name, 실패중=len(f), 실패중비율=len(f) / nF, 성공중비율=(e.fail == 0).sum() / nS,
                         발생시_실패율=e.fail.mean(), 과제안_실패율차=np.mean(w) if w else np.nan, 과제수=len(w),
                         판정시점_중앙=f.t.median(), q25=f.t.quantile(.25), q75=f.t.quantile(.75),
                         **{f"L{L}": int((f.t - L >= 10).sum()) for L in (50, 30, 20, 10)}))
    A = pd.DataFrame(rows); print(A.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"  전체 실패율 {nF/(nF+nS):.2f}.  L열 = 사건 L 스텝 전에 호출(k>=1)이 하나라도 있는 실패 에피소드 수")
    A.to_csv(OUT / f"types_table_{nm}.csv", index=False)
    print("\n[B] 파지 진행 단계로 본 실패 (배타적)")
    f = pg[pg.fail == 1]
    b = f.groupby("stage").agg(n=("init", "size"), 첫파지=("first_hold", "median"), 놓친시점=("lost", "median"),
                               목표일부달성=("goal_ever", lambda x: (x > 0).mean())).reset_index()
    b["비율"] = b.n / nF; print(b.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    s = pg[pg.fail == 0]
    print(f"  참고: 성공 에피소드 중 목표물을 '잡은 것으로 기록' {s.first_hold.notna().mean():.2f}, 첫 파지 중앙 {s.first_hold.median():.0f} 스텝")
    # 실패 에피소드의 유형 조합
    lab = te[te.type.isin(["빈손닫힘_30지속", "물체기울어짐_10지속", "관절한계_2회", "비목표접촉_10지속"])]
    combo = f[["task", "init", "stage"]].merge(lab.groupby(["task", "init"]).type.apply(lambda x: "+".join(sorted(x))).rename("ev").reset_index(), how="left").fillna({"ev": "(지속·반복 사건 없음)"})
    print("\n[C] 실패 에피소드의 지속·반복 사건 조합 상위")
    print(combo.ev.value_counts().head(8).to_string())
    print("\n[D] 진행 단계 x 과제 (실패만)")
    print(pd.crosstab(f.task, f.stage).to_string())
    return pg, te


if __name__ == "__main__":
    for nm, root in (("stage2_A", D.DA), ("stage2_B", D.DB)):
        run(nm, root)
