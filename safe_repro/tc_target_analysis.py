"""+10 미래 Ours Failure Score 타깃 타당성 분석 (모델 학습 없음). 입력: r3 유효 20 + r4 227 상태(읽기만). 출력 results_tc_target/.
후보 단위 값은 R=3 반복 평균, 첫 파지 성공 y = 반복 다수결(반복 간 불일치 0).
조건부 로짓(상태 고정효과): 혼합 상태에서 P(성공 집합 | 성공 수) = exp(β Σ_succ x) / Σ_{|A|=k} exp(β Σ_A x), x 는 상태 안 SD 단위로 표준화.
  β<0 이면 같은 상태 안에서 점수가 낮을수록 성공. 95% CI 는 상태 단위 부트스트랩."""
import json, itertools
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import minimize_scalar
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_tc_target"; OUT.mkdir(exist_ok=True); rng = np.random.default_rng(0)
ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
recs = [json.loads(l) for l in (HERE / "results_tc_r3/full/states.jsonl").read_text().splitlines() if l.strip() and json.loads(l)["order"] in v20]
recs += [json.loads(l) for l in (HERE / "results_tc_r4/full/states.jsonl").read_text().splitlines() if l.strip()]
recs = sorted(recs, key=lambda r: r["order"]); S = len(recs)
LAB = ["정상파지", "접촉만", "닫는중이탈", "빈손", "닫힘없음"]
rows = []
for r in recs:
    L2 = np.zeros((8, 8)); i = 0
    for a in range(8):
        for b in range(a + 1, 8): L2[a, b] = L2[b, a] = r["pair_L2_first10"][i]; i += 1
    for s in range(8):
        reps = []
        for q in range(r["R"]):
            calls = r["fut_score_all"][s][q]; tc = r["t_close"][s][q]; ts = [c[0] for c in calls]; sc = [c[1] for c in calls]
            pre = [x for t_, x in zip(ts, sc) if tc is None or t_ <= tc]; f = (r["fut_score"][s][q] + [np.nan] * 3)[:3]
            reps.append(dict(s10=f[0], s20=f[1], s30=f[2], preclose=pre[-1] if pre else np.nan, smax=max(sc) if sc else np.nan, smean=np.mean(sc) if sc else np.nan,
                             ttc=(tc - r["t"]) if tc is not None else np.nan, succ_end=float(r["success_end"][s][q]), lab=r["result"][s][q]))
        R_ = pd.DataFrame(reps); lab = R_.lab.mode().iloc[0]; lab0 = "정상파지" if lab.startswith("정상파지") else lab
        rows.append(dict(order=r["order"], task=r["task"], suite=r["task"].split("/")[0], trigger=r["trigger"], cand=s, now=r["cand_score_now"][s],
                         **{k: R_[k].mean() for k in ("s10", "s20", "s30", "preclose", "smax", "smean", "ttc", "succ_end")}, s10_repsd=R_.s10.std(ddof=0),
                         lab=lab0, y=int(lab0 == "정상파지"), L2row=L2[s].tolist()))
C = pd.DataFrame(rows); C["d10"] = C.s10 - C.now; C.drop(columns="L2row").to_csv(OUT / "candidates.csv", index=False)
g = C.groupby("order"); mixed = [o for o, x in g if 0 < x.y.sum() < 8]; M = C[C.order.isin(mixed)]
wsd = {k: np.sqrt((C[k] - g[k].transform("mean")).pow(2).mean()) for k in ("now", "s10", "s20", "s30", "preclose", "smax", "smean", "d10", "ttc")}
print(f"상태 {S}, 후보 {len(C)}, 혼합 상태 {len(mixed)} | 후보 라벨 분포 {C.lab.value_counts().to_dict()}")

def clogit(df, col):
    """조건부 로짓 β (상태 안 SD 단위), 부트스트랩 CI"""
    G = []
    for _, x in df.groupby("order"):
        v = x[col].values; y = x.y.values; ok = np.isfinite(v)
        v, y = v[ok], y[ok]; k = int(y.sum())
        if 0 < k < len(y): G.append(((v - v.mean()) / wsd[col], y, [list(c) for c in itertools.combinations(range(len(y)), k)]))
    def nll(b, GG):
        t = 0.0
        for v, y, comb in GG:
            sv = np.array([v[c].sum() for c in comb]) * b; m = sv.max(); t -= b * v[y == 1].sum() - (m + np.log(np.exp(sv - m).sum()))
        return t
    fit = lambda GG: minimize_scalar(lambda b: nll(b, GG), bounds=(-10, 10), method="bounded").x
    b = fit(G); bs = [fit([G[i] for i in rng.integers(0, len(G), len(G))]) for _ in range(300)]
    return b, *np.percentile(bs, [2.5, 97.5]), len(G)
def auc_state(x, col, low_good=True):
    a, b = x[x.y == 1][col].dropna().values, x[x.y == 0][col].dropna().values
    if len(a) == 0 or len(b) == 0: return np.nan
    if not low_good: a, b = -a, -b
    return float(np.mean((a[:, None] < b[None]) + .5 * (a[:, None] == b[None])))

print("\n[1] 라벨별 +10 점수 (전체, 상태 간 차이 포함) 평균 / 중앙값 / 후보 수")
for l in LAB:
    x = C[C.lab == l].s10
    if len(x): print(f"  {l:6s} {x.mean():+.3f} / {x.median():+.3f} / {len(x)}")
print("  상태 평균을 뺀 +10 (혼합 상태, 상태 안 효과만):", {l: round(float((M.s10 - M.groupby('order').s10.transform('mean'))[M.lab == l].mean()), 4) for l in LAB if (M.lab == l).any()})
print("\n[1] 점수 종류별 상태 안 관계 (혼합 상태): 조건부 로짓 β/상태안SD [95% CI] | 상태별 AUROC 평균(낮을수록 성공 가정)")
SC = [("now", "현재 시점"), ("s10", "+10"), ("s20", "+20"), ("s30", "+30"), ("preclose", "닫힘 직전"), ("smax", "롤아웃 중 최대"), ("smean", "롤아웃 중 평균"), ("d10", "+10 − 현재")]
tab1 = []
for k, nm in SC:
    b, lo, hi, n = clogit(M, k); au = np.nanmean([auc_state(x, k) for _, x in M.groupby("order")])
    print(f"  {nm:12s} β {b:+.3f} [{lo:+.3f},{hi:+.3f}] (상태 {n}) | AUROC {au:.3f}"); tab1.append(dict(score=nm, beta=b, lo=lo, hi=hi, auroc=au))
b, lo, hi, n = clogit(M.assign(ttc=M.ttc.fillna(200)), "ttc"); print(f"  첫 닫힘까지 시간(없으면 200) β {b:+.3f} [{lo:+.3f},{hi:+.3f}] | AUROC(짧을수록 성공 가정) {np.nanmean([auc_state(x.assign(ttc=x.ttc.fillna(200)), 'ttc') for _, x in M.groupby('order')]):.3f}")
pd.DataFrame(tab1).to_csv(OUT / "score_variants_within_state.csv", index=False)

print("\n[2] 혼합 상태 안 성공·실패 +10 분포 겹침")
P = []
for o, x in M.groupby("order"):
    a, b_ = x[x.y == 1].s10.values, x[x.y == 0].s10.values; sd = x.s10.std(ddof=0)
    P.append(dict(order=o, task=x.task.iloc[0], trigger=x.trigger.iloc[0], n_succ=len(a), auroc=auc_state(x, "s10"), d=(b_.mean() - a.mean()) / sd if sd > 0 else np.nan,
                  gap=b_.mean() - a.mean(), repsd=x.s10_repsd.mean(), fail_types="/".join(sorted(set(x[x.y == 0].lab)))))
P = pd.DataFrame(P); P.to_csv(OUT / "mixed_states.csv", index=False)
print(f"  상태별 AUROC: 평균 {P.auroc.mean():.3f}, 중앙값 {P.auroc.median():.3f}, >0.5 {int((P.auroc > .5).sum())} / =0.5 {int((P.auroc == .5).sum())} / <0.5 {int((P.auroc < .5).sum())}, 완전 분리(1.0) {int((P.auroc == 1).sum())}, 완전 역전(0.0) {int((P.auroc == 0).sum())}")
print(f"  효과 크기 d(실패평균−성공평균)/상태안SD: 중앙값 {P.d.median():+.2f}, IQR {P.d.quantile(.25):+.2f}~{P.d.quantile(.75):+.2f} | 평균 차 중앙값 {P.gap.median():+.4f} vs 반복 SD 평균 {P.repsd.mean():.4f}")
for k, x in P.groupby("trigger"): print(f"  {'트리거' if k else '비트리거'} {len(x)}개: AUROC 평균 {x.auroc.mean():.3f}")
print("  suite별 AUROC 평균:", {k: (round(x.auroc.mean(), 3), len(x)) for k, x in P.groupby(P.task.str.split('/').str[0])})

print("\n[3] 순위 역전 쌍(성공 후보 +10 > 실패 후보 +10) 분류")
pr = []
for o, x in M.groupby("order"):
    x = x.set_index("cand"); sdv = x.s10.std(ddof=0)
    for i in x.index[x.y == 1]:
        for j in x.index[x.y == 0]:
            d = x.s10[j] - x.s10[i]; L2v = C[(C.order == o) & (C.cand == i)].L2row.iloc[0][j]
            pr.append(dict(order=o, task=x.task.iloc[0], trigger=x.trigger.iloc[0], s=i, f=j, gap=d, inverted=d < 0, tiny=abs(d) < 0.01, small=abs(d) < .5 * sdv,
                           f_lab=x.lab[j], f_noclose=np.isnan(x.ttc[j]), f_later=(np.isnan(x.ttc[j]) or x.ttc[j] > x.ttc[i]), s_closed_pre10=x.ttc[i] < 10, L2=L2v))
PR = pd.DataFrame(pr); q1 = np.percentile(np.concatenate([np.array(r["pair_L2_first10"]) for r in recs]), 25); PR["near"] = PR.L2 < q1
PR.to_csv(OUT / "succ_fail_pairs.csv", index=False)
print(f"  쌍 {len(PR)}, 역전 {int(PR.inverted.sum())} ({PR.inverted.mean():.3f}) | 역전이 과반인 상태 {int((PR.groupby('order').inverted.mean() > .5).sum())}/{PR.order.nunique()}")
feat = [("tiny", "|Δ|<0.01(잡음 수준)"), ("small", "|Δ|<0.5×상태안SD"), ("f_noclose", "실패 후보가 닫지 않음"), ("f_later", "실패 후보가 더 늦게/안 닫음"), ("s_closed_pre10", "성공 후보가 +10 전에 닫음"), ("near", "궤적 거리 하위 25%"), ("trigger", "트리거 상태")]
print("  특징 | 역전 쌍 중 비율 | 정순 쌍 중 비율")
for k, nm in feat: print(f"  {nm:26s} {PR[PR.inverted][k].mean():.3f} | {PR[~PR.inverted][k].mean():.3f}")
print("  실패 후보 라벨별 역전율:", {l: (round(float(x.inverted.mean()), 3), len(x)) for l, x in PR.groupby("f_lab")})
inv_g = PR[PR.inverted].assign(abs_gap=-PR.gap); print(f"  역전 크기(|Δ|) 중앙값 {inv_g.abs_gap.median():.4f}, 90분위 {inv_g.abs_gap.quantile(.9):.4f}; 정순 크기 중앙값 {PR[~PR.inverted].gap.median():.4f}")

print("\n[4] 분산 분해와 후보 선택 정보량")
rep = []
for r in recs:
    for s in range(8):
        for q in range(r["R"]): rep.append((r["order"], s, r["fut_score"][s][q][0]))
RP = pd.DataFrame(rep, columns=["order", "cand", "v"]); tot = RP.v.var(ddof=0)
cm = RP.groupby(["order", "cand"]).v.mean(); sm = RP.groupby("order").v.mean()
v_b = ((cm.groupby(level=0).transform("mean") - RP.v.mean()) ** 2).mean(); v_w = ((cm - cm.groupby(level=0).transform("mean")) ** 2).mean(); v_r = RP.groupby(["order", "cand"]).v.var(ddof=0).mean()
print(f"  +10 분산: 상태 간 {v_b / tot:.3f}, 상태 안 후보 간 {v_w / tot:.4f}, 반복 잡음 {v_r / tot:.6f} (총 {tot:.4f})")
yb = g.y.mean(); print(f"  첫 파지 성공: 상태 간 분산 비율 {yb.var(ddof=0) / C.y.var(ddof=0):.3f}, 상태 안 {1 - yb.var(ddof=0) / C.y.var(ddof=0):.3f}")
rand = g.y.mean(); orc = g.y.max()
def sel(col, low=True):
    return g.apply(lambda x: x.y.values[np.nanargmin(x[col].values) if low else np.nanargmax(x[col].values)] if x[col].notna().any() else x.y.mean(), include_groups=False)
def bootd(v): v = np.asarray(v, float); b = rng.choice(v, (5000, len(v))).mean(1); return v.mean(), *np.percentile(b, [2.5, 97.5])
print("  점수 종류별 '실제값으로 최저 선택' 성공률 (전체) | Random 대비 [CI] | Oracle 이득 중 비율")
tab4 = []
for k, nm in SC + [("ttc", "첫 닫힘 빠른 순")]:
    v = sel(k) if k != "ttc" else g.apply(lambda x: x.y.values[np.argmin(x.ttc.fillna(1e9).values)], include_groups=False)
    m, lo, hi = bootd(v - rand); print(f"  {nm:12s} {v.mean():.3f} | {m:+.3f} [{lo:+.3f},{hi:+.3f}] | {m / (orc - rand).mean():.2f}"); tab4.append(dict(score=nm, sel=v.mean(), d=m, lo=lo, hi=hi))
pd.DataFrame(tab4).to_csv(OUT / "selection_by_score.csv", index=False)
print(f"  Random {rand.mean():.3f}, Oracle {orc.mean():.3f}")
q = pd.qcut(sm, 5, labels=["Q1(안전)", "Q2", "Q3", "Q4", "Q5(위험)"]); s10sel = sel("s10")
print("  상태 위험도(+10 상태 평균) 5분위별: 상태 수 | 성공률 평균 | 혼합 비율 | Random | +10 실제값 선택 | Oracle")
for k in q.cat.categories:
    ix = q[q == k].index; print(f"  {k:8s} {len(ix):3d} | {yb[ix].mean():.3f} | {np.mean([o in mixed for o in ix]):.3f} | {rand[ix].mean():.3f} | {s10sel[ix].mean():.3f} | {orc[ix].mean():.3f}")

print("\n[6] 기존 데이터로 계산 가능한 대체 타깃: 상태 안 정보량")
alt = [("y", "첫 파지 성공(이진)"), ("succ_end", "분기 창 안 과제 성공"), ("ttc", "첫 닫힘까지 시간")]
for k, nm in alt:
    col = C[k] if k != "ttc" else C.ttc.fillna(200)
    w = col - col.groupby(C.order).transform("mean"); share = (w ** 2).mean() / col.var(ddof=0) if col.var(ddof=0) > 0 else np.nan
    var_states = int((col.groupby(C.order).nunique() > 1).sum())
    print(f"  {nm:16s} 상태 안 분산 비율 {share:.3f} | 상태 안에서 값이 갈리는 상태 {var_states}/{S} | 평균 {col.mean():.3f}")
print(f"  세부 라벨 5종이 상태 안에서 2종 이상인 상태 {int((C.groupby('order').lab.nunique() > 1).sum())}/{S}")
# 영상 후보: 역전이 크고(실패 후보가 확실히 더 낮은 점수) 서로 다른 실패 유형
vid = PR[PR.inverted].assign(a=-PR.gap).sort_values("a", ascending=False).drop_duplicates("order")
pick = pd.concat([vid[vid.f_lab == l].head(1) for l in vid.f_lab.unique()] + [vid.head(2)]).drop_duplicates("order").head(5)
ok = PR[~PR.inverted].sort_values("gap", ascending=False).drop_duplicates("order").head(1)
pd.concat([pick.assign(kind="역전"), ok.assign(kind="정순(대조)")]).to_csv(OUT / "video_cases.csv", index=False)
print("\n영상 사례:"); print(pd.concat([pick.assign(kind="역전"), ok.assign(kind="정순")])[["kind", "order", "task", "s", "f", "gap", "f_lab", "trigger"]].to_string(index=False))
