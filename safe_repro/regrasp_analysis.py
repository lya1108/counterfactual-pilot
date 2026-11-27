"""기존 π0.5 의 자발적 재파지(복구) 능력 분석. 기존 데이터만 사용, 학습·수집 없음. 출력: results_regrasp/.
대상: 첫 파지 뒤 10 스텝 이상 물체가 손에서 떨어진('놓음') 에피소드.
  A 재파지 후 성공   : 최종 성공, 놓을 때 목표 미달성(15스텝 내), 이후 다시 잡음 (42)
  B 재파지했지만 실패 : '잡았다놓침' 최종 실패 중 이후 다시 잡은 것
  C 재파지 없이 실패  : '잡았다놓침' 최종 실패 중 다시 잡지 않은 것
물리량은 시뮬레이터 특권 정보(진단용). 관측된 차이일 뿐 원인으로 단정하지 않는다.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; DG, OUT = HERE / "results_diag", HERE / "results_regrasp"
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50)
E = pd.read_csv(DG / "grasp_episodes.csv"); K = pd.read_csv(DG / "grasp_release_kind.csv")[["task", "init", "kind"]]
E = E[E.t_rel.notna()].merge(pd.read_csv(OUT / "release_labels.csv"), on=["task", "init"])
print("놓음 기록 전체:", len(E), "| 정상 내려놓기(물체별 목표 술어 충족)로 제외:", int(E.placed_ok.sum()))
E = E[~E.placed_ok].copy(); E["rehold"] = E.rehold_same
E["grp"] = np.where((E.fail == 0) & E.rehold.astype(bool), "A 재파지후 성공",
           np.where((E.fail == 1) & (E.stage == "잡았다놓침") & E.rehold.astype(bool), "B 재파지했지만 실패",
           np.where((E.fail == 1) & (E.stage == "잡았다놓침"), "C 재파지 없이 실패", "기타")))
E = E[E.grp != "기타"]
paths = {}; maxstep = {}
for src in ("stage2_A", "stage3_A"):
    for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
        if l.strip():
            j = json.loads(l); key = (f"{j['suite']}/t{j['task']}", j["init"]); paths[key] = HERE / "data" / src / j["npz"]
            if not j["success"]: maxstep[j["suite"]] = max(maxstep.get(j["suite"], 0), j["n_steps"])
def qang(q, q0): return 2 * np.arccos(np.abs((q * q0).sum(-1)).clip(0, 1))
rows = []
for r in E.itertuples():
    z = np.load(paths[(r.task, r.init)]); st = z["step"].astype(int); pos = {s: a for a, s in enumerate(st)}
    names = [str(x) for x in z["object_names"]]; j = names.index(r.obj); gi = [names.index(str(g)) for g in z["goal_objects"] if str(g) in names] or list(range(len(names)))
    H = z["obj_touch"] & ~z["obj_support"]; hj = H[:, j]; hg = hj; a = pos[int(r.t_rel)]; T = len(st)
    P, eef, op = z["obj_pos"][:, j], z["eef"], z["opening"]; tilt = qang(z["obj_quat"][:, j], z["obj_quat0"][j][None])
    # 놓은 뒤 물체가 멈춘 시점: 5 스텝 이동량 < 2mm 가 처음 되는 곳
    rest = next((b for b in range(a, T - 5) if np.linalg.norm(P[b + 5] - P[b]) < 0.002), T - 1)
    run = (np.convolve(hg[a + 10:].astype(int), np.ones(3, int), "valid") == 3) if T - a - 10 >= 3 else np.zeros(1, bool)
    b = a + 10 + int(np.argmax(run)) if run.any() else None                    # 재파지 시작 인덱스
    end = b if b is not None else T
    seg = slice(a, end); dmin = np.linalg.norm(P[seg] - eef[seg], axis=1)
    closed = op[seg] < 0.5 * (op[:a].max() + op[:a].min())                      # 그리퍼를 닫은 스텝
    d = dict(task=r.task, init=r.init, grp=r.grp, kind=r.kind if hasattr(r, "kind") else None, t_rel=int(r.t_rel), 남은예산=maxstep[r.task.split("/")[0]] - int(r.t_rel),
             파지유지=r.t_rel - r.fh, 놓은높이=r.h_rel, 그리퍼열림=bool(r.open_delta > 0.01),
             정지후_높이=float(P[rest, 2] - P[0, 2]), 정지후_기울기=float(tilt[rest]), 기울기변화=float(tilt[rest] - tilt[max(a - 3, 0)]), 정지후_초기위치거리=float(np.linalg.norm(P[rest, :2] - P[0, :2])),
             낙하이동=float(np.linalg.norm(P[rest] - P[a])), 정지까지=int(st[rest] - st[a]), 물체_이후이동=float(np.linalg.norm(P[min(end, T) - 1] - P[rest])),
             놓은뒤_손물체_최소거리=float(dmin[10:].min()) if len(dmin) > 10 else np.nan, 놓은뒤30_손이동=float(np.linalg.norm(eef[min(a + 30, T - 1)] - eef[a])),
             놓은뒤_닫은비율=float(closed.mean()), 놓은뒤_접촉=bool(z["obj_touch"][a + 10:end, j].any()) if end > a + 10 else False,
             재파지까지=int(st[b] - st[a]) if b is not None else np.nan, 재파지후_종료까지=int(st[-1] - st[b]) if b is not None else np.nan,
             재놓침횟수=int(((~hg[b:-1]) & hg[b + 1:]).sum()) if b is not None else np.nan, 재파지위치_초기거리=float(np.linalg.norm(P[b, :2] - P[0, :2])) if b is not None else np.nan,
             종료시_잡고있음=bool(hg[-5:].any()), 목표술어_한번이라도=bool(z["goal"][a:].all(1).any()))
    if b is not None:   # 재파지 후 행동 요약
        e2 = eef[b:]; d.update(재파지후_손이동거리=float(np.linalg.norm(np.diff(e2, axis=0), axis=1).sum()), 재파지후_최대상승=float(e2[:, 2].max() - e2[0, 2]),
                               재파지유지=int(next((q for q in range(b, T - 10) if not hg[q:q + 10].any()), T) - b))
    rows.append(d)
R = pd.DataFrame(rows).merge(K, on=["task", "init"], how="left", suffixes=("_x", "")).drop(columns=["kind_x"]); R["kind"] = np.where(R.그리퍼열림, "그리퍼를 열어 놓음", "닫힌 채 빠짐")
R.to_csv(OUT / "regrasp_episodes.csv", index=False)
print("=== [1] 과제별 건수 ==="); x = pd.crosstab(R.task.str.replace("libero_", ""), R.grp); x["재파지율"] = ((x.iloc[:, 0] + x.iloc[:, 1]) / x.sum(1)).round(2); x["재파지시_성공률"] = (x.iloc[:, 0] / (x.iloc[:, 0] + x.iloc[:, 1])).round(2)
print(x.to_string()); x.to_csv(OUT / "regrasp_by_task.csv"); print("합계:", R.grp.value_counts().to_dict())
print("\n=== [2,3] 재파지 시점과 이후 행동 (A, B) ===")
q = lambda s: f"{s.quantile(.25):.0f}/{s.median():.0f}/{s.quantile(.75):.0f}"
for g, h in R[R.grp.str[0].isin(["A", "B"])].groupby("grp"):
    print(f"{g} (n={len(h)}): 놓은 뒤 재파지까지 4분위 {q(h.재파지까지)} 스텝 (최소 {h.재파지까지.min():.0f}, 최대 {h.재파지까지.max():.0f}) | 재파지 후 종료까지 {q(h.재파지후_종료까지)} | 재파지 유지 {q(h.재파지유지)} | 재파지 후 다시 잡은 횟수 {h.재놓침횟수.mean():.2f} | 재파지 후 최대 상승 {h.재파지후_최대상승.median():.3f} m | 종료 시 잡고 있음 {h.종료시_잡고있음.mean():.2f}")
print("\n=== [4] 세 군 비교 (중앙값; 비율은 평균) ===")
med = ["t_rel", "남은예산", "파지유지", "놓은높이", "정지후_높이", "정지후_기울기", "기울기변화", "정지후_초기위치거리", "낙하이동", "놓은뒤_손물체_최소거리", "놓은뒤30_손이동", "놓은뒤_닫은비율"]
T1 = R.groupby("grp")[med].median().T; T2 = R.assign(열어놓음=R.kind == "그리퍼를 열어 놓음", 기울어짐=R.정지후_기울기 > 0.5, 바닥아래=R.정지후_높이 < -0.03, 예산50미만=R.남은예산 < 50).groupby("grp")[["열어놓음", "기울어짐", "바닥아래", "예산50미만", "놓은뒤_접촉"]].mean().T
T = pd.concat([T1, T2]); T.loc["n"] = R.grp.value_counts(); print(T.round(3).to_string()); T.to_csv(OUT / "regrasp_group_compare.csv")
print("\n과제를 맞춘 비교 (A 또는 B 가 있고 C 도 있는 과제 안에서, 재파지한 쪽이 값이 더 클 확률):")
def auc(p, n): p, n = np.asarray(p, float), np.asarray(n, float); return ((p[:, None] > n[None, :]).sum() + .5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))
R["re"] = R.grp.str[0].isin(["A", "B"]).astype(int); rng = np.random.default_rng(0); out = []
for c in med + ["그리퍼열림"]:
    num = den = 0; parts = []
    for t, h in R.groupby("task"):
        p, n = h[h.re == 1][c].dropna().astype(float).values, h[h.re == 0][c].dropna().astype(float).values
        if len(p) >= 2 and len(n) >= 2: num += auc(p, n) * len(p) * len(n); den += len(p) * len(n); parts.append((p, n))
    bs = [sum(auc(rng.choice(p, len(p)), rng.choice(n, len(n))) * len(p) * len(n) for p, n in parts) / den for _ in range(300)]
    out.append(dict(변수=c, 확률=round(num / den, 3), lo=round(np.percentile(bs, 2.5), 2), hi=round(np.percentile(bs, 97.5), 2), 과제수=len(parts), 쌍=den))
o = pd.DataFrame(out); print(o.to_string(index=False)); o.to_csv(OUT / "regrasp_within_task.csv", index=False)
print("\nA(성공) vs B(재파지했지만 실패), 과제 안:"); out = []
RB = R[R.re == 1].assign(ok=lambda x: (x.grp.str[0] == "A").astype(int))
for c in ["t_rel", "남은예산", "재파지까지", "정지후_기울기", "정지후_초기위치거리", "놓은높이", "재파지유지", "재파지후_최대상승", "재놓침횟수"]:
    num = den = 0
    for t, h in RB.groupby("task"):
        p, n = h[h.ok == 1][c].dropna().values, h[h.ok == 0][c].dropna().values
        if len(p) >= 2 and len(n) >= 2: num += auc(p, n) * len(p) * len(n); den += len(p) * len(n)
    out.append(dict(변수=c, A가_더클확률=round(num / den, 3) if den else np.nan, 쌍=den, A중앙=RB[RB.ok == 1][c].median(), B중앙=RB[RB.ok == 0][c].median()))
print(pd.DataFrame(out).to_string(index=False))
print("\n=== [5] 조건별 재파지율·성공 전환율 (전체 256건, 과제 혼합이라 과제 효과가 섞여 있음) ===")
R["succ"] = (R.grp.str[0] == "A").astype(int)
def cut(name, s):
    t = R.groupby(s).agg(n=("re", "size"), 재파지율=("re", "mean"), 최종성공률=("succ", "mean")).round(2); t.index.name = name; print(t.to_string()); print()
cut("놓는 방식", R.kind); cut("남은 예산", pd.cut(R.남은예산, [-1, 50, 100, 150, 600])); cut("정지 후 기울기(rad)", pd.cut(R.정지후_기울기, [-1, 0.2, 0.5, 1.2, 4]))
cut("정지 후 초기위치에서 거리(m)", pd.cut(R.정지후_초기위치거리, [-1, 0.03, 0.1, 0.2, 2])); cut("정지 후 높이(m)", pd.cut(R.정지후_높이, [-2, -0.03, 0.02, 0.08, 2]))
print("=== [6] 재파지 없이 실패한 C 의 놓은 뒤 행동 ===")
Cc = R[R.grp.str[0] == "C"]
Cc = Cc.assign(행동=np.where(Cc.남은예산 < 30, "시간 없음(<30스텝)", np.where(Cc.놓은뒤_접촉, "물체를 다시 건드렸으나 못 듦", np.where(Cc.놓은뒤_손물체_최소거리 < 0.05, "5cm 안까지 접근했으나 접촉 없음", np.where(Cc.놓은뒤30_손이동 < 0.02, "거의 안 움직임", "물체에서 멀어진 채 다른 동작")))))
print(Cc.행동.value_counts().to_string()); print(pd.crosstab(Cc.행동, Cc.kind).to_string()); Cc.to_csv(OUT / "regrasp_no_retry.csv", index=False)
print(pd.crosstab(Cc.task.str.replace("libero_", ""), Cc.행동).to_string())
