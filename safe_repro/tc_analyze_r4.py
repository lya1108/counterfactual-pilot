"""r3 유효 20개 + r4 수집분 통합 분석 (학습 없음). 중점: 동일 상태 안 성공·실패 후보 구분.
첫 파지 성공 = '정상파지'로 시작. 후보 라벨 = 3회 반복 다수결(반복 간 불일치는 별도 집계).
출력: results_tc_r4/analysis/candidates_summary.csv, 콘솔 통계.
"""
import json
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_tc_r4" / "analysis"; OUT.mkdir(exist_ok=True)
ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
recs = [json.loads(l) for l in (HERE / "results_tc_r3/full/states.jsonl").read_text().splitlines() if l.strip() and json.loads(l)["order"] in v20]
f4 = HERE / "results_tc_r4/full/states.jsonl"; recs += [json.loads(l) for l in f4.read_text().splitlines() if l.strip()]
exf = HERE / "results_tc_r4/full/excluded.jsonl"; EX = [json.loads(l) for l in exf.read_text().splitlines()] if exf.exists() else []
recs = [r for r in recs if all(r["checks"].values())]
rng = np.random.default_rng(0); HZ = ["now", "+10", "+20", "+30"]
rows = []
for r in recs:
    for s in range(8):
        F = np.array([(f + [np.nan] * 3)[:3] for f in r["fut_score"][s]], float)
        ok = [x.startswith("정상파지") for x in r["result"][s]]
        tcl = [(x - r["t"]) if x is not None else np.nan for x in r["t_close"][s]]
        row = dict(order=r["order"], task=r["task"], init=r["init"], k=r["k"], trigger=r["trigger"], cand=s, tries=r.get("tries", 1),
                   s_now=r["cand_score_now"][s], grasp_rate=float(np.mean(ok)), y=int(np.mean(ok) >= .5), results="|".join(r["result"][s]),
                   close_after=np.nanmin(tcl) if np.isfinite(tcl).any() else np.nan)
        for h in range(3):
            for q in range(F.shape[0]): row[f"s{HZ[h+1]}_r{q}"] = F[q, h]
            row[f"s{HZ[h+1]}"] = np.nanmean(F[:, h]) if np.isfinite(F[:, h]).any() else np.nan
            row[f"s{HZ[h+1]}_sd"] = np.nanstd(F[:, h]) if np.isfinite(F[:, h]).sum() > 1 else np.nan
        rows.append(row)
C = pd.DataFrame(rows).rename(columns={"s_now": "snow"}); C.to_csv(OUT / "candidates_summary.csv", index=False)
col = {"now": "snow", "+10": "s+10", "+20": "s+20", "+30": "s+30"}
g = C.groupby("order"); ns = len(recs)
print(f"상태 {ns}개 (r3 유지 {len(v20 & set(C.order))}, r4 {ns - len(v20 & set(C.order))}), 후보 {len(C)}개, 제외 {len(EX)}개 -> {OUT}")
tr = pd.Series([r.get("tries", 1) for r in recs]); print(f"재시도 횟수 분포: {tr.value_counts().sort_index().to_dict()}  | 제외 사유: {[ (e['order'], e['reason']) for e in EX]}")
print(f"과제 수 {C.task.nunique()}, 트리거 상태 {int(g.trigger.first().sum())}")

def boot_states(vals, n=5000):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0: return np.nan, (np.nan, np.nan), 0
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]; return float(v.mean()), tuple(np.percentile(b, [2.5, 97.5])), len(v)

st = g.y.agg(lambda x: "전부 성공" if x.all() else ("전부 실패" if not x.any() else "혼합"))
mixed = list(st[st == "혼합"].index)
print("\n[A] 상태 구성 / 행동 선택 여지")
print(f"  상태별 후보 결과: {st.value_counts().to_dict()}  | 혼합 비율 {len(mixed)/ns:.3f}")
for t_ in (True, False):
    sub = st[g.trigger.first() == t_]; print(f"  {'트리거' if t_ else '비트리거'} {len(sub)}개: {sub.value_counts().to_dict()}")
print(f"  반복 간 성공/실패 불일치 후보 {int((~C.grasp_rate.isin([0,1])).sum())}/{len(C)}")

print("\n[B] 동일 상태 안 성공·실패 후보 구분 (혼합 상태만, 상태 단위 부트스트랩 95% CI)")
def pair_acc(cc, c):
    s_ = cc[cc.y == 1][c].dropna().values; f_ = cc[cc.y == 0][c].dropna().values
    if len(s_) == 0 or len(f_) == 0: return None
    return float(np.mean([(a < b) + 0.5 * (a == b) for a in s_ for b in f_]))
def perm_p(c, n=5000):
    obs = np.nanmean([pair_acc(g.get_group(o), c) for o in mixed if pair_acc(g.get_group(o), c) is not None]); cnt = 0
    groups = [g.get_group(o)[[c, "y"]].dropna() for o in mixed]
    for _ in range(n):
        v = []
        for cc in groups:
            cc = cc.assign(y=rng.permutation(cc.y.values)); a = pair_acc(cc, c)
            if a is not None: v.append(a)
        cnt += abs(np.mean(v) - .5) >= abs(obs - .5)
    return (cnt + 1) / (n + 1)
for h in HZ:
    c = col[h]; acc = [pair_acc(g.get_group(o), c) for o in mixed]; m, ci, n = boot_states(acc)
    rho = [spearmanr(g.get_group(o)[c], g.get_group(o).grasp_rate)[0] for o in mixed if g.get_group(o)[c].notna().sum() > 2]
    low_ok = np.mean([g.get_group(o).loc[g.get_group(o)[c].idxmin(), "y"] for o in mixed if g.get_group(o)[c].notna().any()])
    print(f"  {h:>4}: 쌍별 정확도(성공 후보 점수가 더 낮음) {m:.3f} [{ci[0]:.3f}-{ci[1]:.3f}] 상태 {n}개, 순열 p={perm_p(c):.3f} | "
          f"상태 안 Spearman(점수, 성공률) 중앙값 {np.nanmedian(rho):+.3f} | 최저점 후보가 성공인 상태 비율 {low_ok:.3f} (무작위 기대 {np.mean([g.get_group(o).y.mean() for o in mixed]):.3f})")
print("  닫힘 이전 시점만 (+20/+30 점수 계산 시점에 두 후보 모두 아직 닫지 않은 쌍):")
for h, lim in (("+20", 20), ("+30", 30)):
    acc = []
    for o in mixed:
        cc = g.get_group(o); cc = cc[cc.close_after >= lim]; a = pair_acc(cc, col[h]); acc.append(a)
    m, ci, n = boot_states(acc); print(f"   {h}: {m:.3f} [{ci[0]:.3f}-{ci[1]:.3f}] 상태 {n}개")

print("\n[C] 참고: 전체 후보 AUROC(상태 간 차이 포함, 낮은 점수=성공)")
print("  " + ", ".join(f"{h} {roc_auc_score(C.y[C[col[h]].notna()], -C[col[h]].dropna()):.3f}" for h in HZ))

print("\n[D] 선택 규칙별 첫 파지 성공률 (사후 계산, 학습 아님; 상태 단위 부트스트랩)")
def sel(rule, states):
    v = []
    for o in states:
        cc = g.get_group(o)
        if rule == "baseline": v.append(cc[cc.cand == 0].y.iloc[0])
        elif rule == "random": v.append(cc.y.mean())
        elif rule == "oracle": v.append(float(cc.y.max()))
        else: v.append(cc.loc[cc[col[rule]].idxmin(), "y"] if cc[col[rule]].notna().any() else np.nan)
    return boot_states(v)
for lab, states in (("전체", list(g.groups)), ("트리거", [o for o in g.groups if g.get_group(o).trigger.iloc[0]]), ("혼합", mixed)):
    out = []
    for rule in ("baseline", "random", "now", "+10", "+20", "+30", "oracle"):
        m, ci, n = sel(rule, states); out.append(f"{ {'baseline':'Baseline(후보0)','random':'Random','oracle':'Oracle'}.get(rule, '최저 '+rule)} {m:.3f} [{ci[0]:.2f}-{ci[1]:.2f}]")
    print(f"  {lab}({len(states)}): " + " | ".join(out))

print("\n[E] 후보 다양성")
pr = []
for r in recs:
    cc = C[C.order == r["order"]].sort_values("cand"); m = cc["s+10"].values; y = cc.y.values; i = 0
    for a in range(8):
        for b in range(a + 1, 8): pr.append((r["pair_L2_first10"][i], abs(m[a] - m[b]), int(y[a] != y[b]), r["order"] in mixed)); i += 1
P = pd.DataFrame(pr, columns=["L2", "dscore", "ydiff", "mixed"])
print(f"  앞 10스텝 L2: 중앙값 {P.L2.median():.3f}, IQR {P.L2.quantile(.25):.3f}-{P.L2.quantile(.75):.3f}; 혼합 상태 {P[P.mixed].L2.median():.3f} vs 비혼합 {P[~P.mixed].L2.median():.3f}")
print(f"  궤적 거리 vs +10 점수 차 Spearman {spearmanr(P.L2, P.dscore, nan_policy='omit')[0]:.3f}, vs 결과 다름 {spearmanr(P.L2, P.ydiff)[0]:.3f}")
q = pd.qcut(P.L2, 4, labels=["Q1(가까움)", "Q2", "Q3", "Q4(멂)"]); print("  거리 사분위별 결과가 다른 쌍 비율:", {str(k): round(float(v), 3) for k, v in P.groupby(q, observed=True).ydiff.mean().items()})
for h in ("+10", "+20", "+30"):
    w = g[col[h]].std(ddof=0); b = g[col[h]].mean().std(ddof=0); sd = C[f"s{h}_sd"]
    print(f"  {h}: 상태 안 후보 간 SD 중앙값 {w.median():.4f} | 상태 간 SD {b:.4f} | 반복 SD 평균 {sd.mean():.4f}, 최대 {sd.max():.4f}")
print(f"  반복 경로가 갈라진 후보 {sum(not all(x) for r in recs for x in r['rep_same_actions'])}/{8*ns}")
tc = C.close_after.dropna(); print(f"  분기 후 첫 닫힘 스텝 중앙값 {tc.median():.0f}; +10/+20/+30 이전 닫힘 비율 {[round(float((tc < h).mean()), 3) for h in (10, 20, 30)]}")
