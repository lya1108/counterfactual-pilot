"""파지 직후 '미래 놓침' 예측 가능성 진단. 학습·수집 없음, 기존 파일 수정 없음.
입력: stage2_A + stage3_A npz, results_diag/loto1000_scores.csv(기존 Ours LOTO 점수), why_episodes.csv.
모든 값은 호출 시점 c(=10k 스텝) 이하 정보만 쓴다. 물리량은 시뮬레이터 특권 정보이며 진단용이다.
정렬: d = 파지 후 경과(1~10 -> '10', 11~20 -> '20', 21~30 -> '30'). 호출이 10 스텝마다라 칸마다 호출이 정확히 하나.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
OUT = HERE / "results_diag"; rng = np.random.default_rng(0); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50)
ROOTS = (HERE / "data/stage2_A", HERE / "data/stage3_A")
PH = ["opening", "open_d", "slip", "rel_dist", "tilt", "tilt_d", "flick", "sup_touch", "robot_c", "other_touch", "lift", "eef_z", "eef_speed", "grasp_t", "clock"]
PHN = dict(opening="그리퍼 벌어짐", open_d="벌어짐 변화(파지 후)", slip="손-물체 상대위치 변화", rel_dist="손-물체 거리", tilt="물체 기울기", tilt_d="기울기 변화(파지 후)",
           flick="파지 접촉 끊김 비율", sup_touch="들린 물체가 다른 면에 닿음", robot_c="로봇 몸체 접촉", other_touch="다른 물체 접촉", lift="들어올린 높이", eef_z="손 높이",
           eef_speed="손 속도", grasp_t="파지 시각(늦을수록)", clock="호출 번호")

def qang(q, q0): return 2 * np.arccos(np.abs((q * q0).sum(-1)).clip(0, 1))

ep = pd.read_csv(OUT / "why_episodes.csv"); epi = {(r.task, r.init): r for r in ep.itertuples()}
ce, cc = OUT / "grasp_episodes.csv", OUT / "grasp_calls.csv"
X = {}
for r_ in ROOTS:
    for l in (r_ / "episodes.jsonl").read_text().splitlines():
        if l.strip():
            j = json.loads(l); X[(f"{j['suite']}/t{j['task']}", j["init"])] = r_ / j["npz"]
if ce.exists() and cc.exists(): E, C = pd.read_csv(ce), pd.read_csv(cc)
else:
    er, cr = [], []
    for (t, i), p in X.items():
        r = epi[(t, i)]
        if np.isnan(r.first_hold): continue
        z = np.load(p); st = z["step"].astype(int); pos = {s: a for a, s in enumerate(st)}
        names = [str(x) for x in z["object_names"]]; gi = [names.index(str(g)) for g in z["goal_objects"] if str(g) in names]
        H = z["obj_touch"] & ~z["obj_support"]; hg = H[:, gi].any(1) if gi else H.any(1); gi = gi or list(range(len(names)))
        a0 = pos[int(r.first_hold)]; j = gi[int(np.argmax(H[a0:a0 + 3][:, gi].all(0)))]         # 처음 잡힌 목표 물체
        op, eef, P, Q = z["opening"], z["eef"], z["obj_pos"][:, j], z["obj_quat"][:, j]; goal = z["goal"].all(1)
        t_rel = r.lost - 10 if not np.isnan(r.lost) else np.nan
        d = dict(task=t, init=i, fail=r.fail, stage=r.stage, fh=r.first_hold, t_rel=t_rel, n_steps=r.n_steps, obj=names[j])
        if not np.isnan(t_rel):
            a = pos[int(t_rel)]; lo, hi = max(a - 5, 0), min(a + 5, len(st) - 1)
            oth = [g for g in gi if g != j]
            d.update(open_delta=float(op[hi] - op[lo]), goal15=bool(goal[a:a + 16].any()), goal_later=bool(goal[a:].any()), h_rel=float(P[a, 2] - P[0, 2]),
                     rehold=bool((np.convolve(hg[a + 10:].astype(int), np.ones(3, int), "valid") == 3).any()) if len(hg) - a - 10 >= 3 else False,
                     d_target=float(np.linalg.norm(P[a, :2] - z["obj_pos"][a, oth[0], :2])) if oth else np.nan, eefspd_rel=float(np.linalg.norm(eef[a] - eef[lo])))
        er.append(d)
        rel0 = P[min(a0 + 2, len(st) - 1)] - eef[min(a0 + 2, len(st) - 1)]; tilt_all = qang(Q, z["obj_quat0"][j][None]); others = [q for q in range(len(names)) if q != j]
        for k, c in enumerate(z["call_step"].astype(int)):
            if c <= r.first_hold or c not in pos: continue
            a = pos[c]; w = slice(a0, a + 1)
            cr.append(dict(task=t, init=i, k=k, c=c, hold=bool(hg[a]), since=c - r.first_hold, opening=op[a], open_d=op[a] - op[min(a0 + 2, a)], slip=np.linalg.norm(P[a] - eef[a] - rel0),
                           rel_dist=np.linalg.norm(P[a] - eef[a]), tilt=tilt_all[a], tilt_d=tilt_all[a] - tilt_all[a0], flick=1 - H[w, j].mean(), sup_touch=z["obj_support"][w, j].mean(),
                           robot_c=z["obj_robot"][w, j].mean(), other_touch=z["obj_touch"][w][:, others].any(1).mean() if others else 0.0, lift=P[a, 2] - P[0, 2], eef_z=eef[a, 2],
                           eef_speed=np.linalg.norm(eef[a] - eef[max(a - 10, 0)]), grasp_t=r.first_hold, clock=k))
    E, C = pd.DataFrame(er), pd.DataFrame(cr); E.to_csv(ce, index=False); C.to_csv(cc, index=False)

sc = pd.read_csv(OUT / "loto1000_scores.csv")[["task", "init", "k", "score"]]
C = C.merge(sc, on=["task", "init", "k"]).merge(E[["task", "init", "fail", "stage", "t_rel", "open_delta", "goal15", "rehold"]], on=["task", "init"])
C["rem"] = C.t_rel - C.c; C["pre"] = C.t_rel.isna() | (C.c < C.t_rel)
# 표본 정의: 양성 = '잡았다놓침' 실패, 음성 = 최종 성공. 둘 다 그 시점에 잡고 있고 아직 놓기 전.
C["y"] = np.where((C.fail == 1) & (C.stage == "잡았다놓침"), 1, np.where(C.fail == 0, 0, -1))
S = C[(C.y >= 0) & C.hold & C.pre].copy(); S["d"] = (10 * np.ceil(S.since / 10)).astype(int)
E["regrasp_succ"] = (E.fail == 0) & E.t_rel.notna() & ~E.goal15.fillna(False).astype(bool) & E.rehold.fillna(False).astype(bool)
S = S.merge(E[["task", "init", "regrasp_succ"]], on=["task", "init"])

def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    return ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))
def pair(g, col="score", strata=("task",)):
    num = den = 0.0
    for _, h in g.groupby(list(strata)):
        p, n = h[h.y == 1][col].values, h[h.y == 0][col].values
        if len(p) and len(n): num += auc(p, n) * len(p) * len(n); den += len(p) * len(n)
    return (num / den if den else np.nan), int(den)
def boot(g, fn, B=300):
    g = g.assign(eid=g.task + "#" + g.init.astype(str)); idx = {e: h for e, h in g.groupby("eid")}
    grp = g.drop_duplicates("eid").groupby(["task", "y"]).eid.apply(list); bs = []
    for _ in range(B):
        bs.append(fn(pd.concat([idx[e] for ids in grp for e in rng.choice(ids, len(ids))])))
    return np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
def cell(g, col="score", strata=("task",), B=300, minpairs=30):
    a, n = pair(g, col, strata)
    if n < minpairs: return f"— (쌍 {n})"
    lo, hi = boot(g, lambda x: pair(x, col, strata)[0], B); return f"{a:.2f} [{lo:.2f},{hi:.2f}]"
def nfs(g): return f"{g[g.y==1].drop_duplicates(['task','init']).shape[0]}/{g[g.y==0].drop_duplicates(['task','init']).shape[0]}"

stage = sys.argv[1] if len(sys.argv) > 1 else "all"

if stage in ("all", "0"):
    print("===== [0] 놓는 방식 구분 (조건 8) =====")
    R = E[E.t_rel.notna()].copy(); R["grp"] = np.where(R.fail == 1, np.where(R.stage == "잡았다놓침", "실패:잡았다놓침", "실패:기타"), "성공")
    R["opened"] = R.open_delta > 0.01
    print(R.groupby("grp").agg(n=("init", "size"), 그리퍼열어놓음=("opened", "mean"), 놓은뒤15스텝내_목표달성=("goal15", "mean"), 이후_목표달성=("goal_later", "mean"), 다시잡음=("rehold", "mean"),
                               놓은높이_중앙=("h_rel", "median"), 목표물체까지_수평거리=("d_target", "median"), 파지후_놓기까지=("t_rel", lambda x: np.nan)).drop(columns="파지후_놓기까지").round(3).to_string())
    R["hold_len"] = R.t_rel - R.fh; print("\n파지 ~ 놓기 길이(스텝) 4분위:"); print(R.groupby("grp").hold_len.quantile([.1, .25, .5, .75]).unstack().round(0).to_string())
    f = R[R.grp == "실패:잡았다놓침"]; f = f.assign(kind=np.where(f.opened, "그리퍼를 열어 놓음", "닫힌 채 빠짐"), high=f.h_rel > 0.03)
    print("\n'잡았다놓침' 실패 214개의 놓는 순간: ", f.kind.value_counts().to_dict(), " / 바닥보다 3cm 이상 높은 곳에서:", int(f.high.sum()))
    print(pd.crosstab(f.task.str.replace("libero_", ""), [f.kind]).assign(놓은높이=f.groupby(f.task.str.replace("libero_", "")).h_rel.median().round(3), 목표거리=f.groupby(f.task.str.replace("libero_", "")).d_target.median().round(3)).to_string())
    s = E[E.fail == 0]; print(f"\n성공 411개: 파지 기록 {int(s.fh.notna().sum())}, 그중 '놓은 기록'(10스텝 이상 손에서 떨어짐) {int(s.t_rel.notna().sum())}, "
                              f"그중 목표 미달성 상태로 놓았다가 다시 잡아 성공 {int(s.regrasp_succ.sum())}")
    f.to_csv(OUT / "grasp_release_kind.csv", index=False)

if stage in ("all", "1"):
    print("\n===== [1] 파지 정렬: 기존 Ours 점수의 과제 안 AUROC [95% CI]  (양성 '잡았다놓침' 실패 / 음성 성공, 둘 다 잡고 있음) =====")
    rows = []
    for d in (10, 20, 30):
        g = S[S.d == d]
        for lab, m in (("전체", g.y >= 0), ("놓침까지 >=20", (g.y == 0) | (g.rem >= 20)), (">=40", (g.y == 0) | (g.rem >= 40)), (">=60", (g.y == 0) | (g.rem >= 60))):
            h = g[m]; rows.append(dict(파지후=d, 조건=lab, 실패_성공=nfs(h), 과제수=sum(1 for _, q in h.groupby("task") if q.y.nunique() == 2), Ours=cell(h), Ours_같은호출끼리=cell(h, strata=("task", "k")),
                                       호출번호만=cell(h, "clock"), 재파지성공제외=cell(h[~h.regrasp_succ])))
    r = pd.DataFrame(rows); print(r.to_string(index=False)); r.to_csv(OUT / "grasp_ours_aligned.csv", index=False)
    print("\n[과제별, 파지 후 20스텝, 놓침까지 >=20]  (실패/성공 각 5개 이상만 CI; 나머지는 참고)")
    g = S[(S.d == 20) & ((S.y == 0) | (S.rem >= 20))]; rows = []
    for t, h in g.groupby("task"):
        nf, ns = (h.y == 1).sum(), (h.y == 0).sum()
        if nf < 3 or ns < 3: rows.append(dict(task=t.replace("libero_", ""), 실패=nf, 성공=ns, Ours="—", 남은스텝_중앙=h[h.y == 1].rem.median())); continue
        rows.append(dict(task=t.replace("libero_", ""), 실패=nf, 성공=ns, Ours=cell(h, minpairs=1) if min(nf, ns) >= 5 else f"{pair(h)[0]:.2f} (참고)", 남은스텝_중앙=h[h.y == 1].rem.median()))
    r = pd.DataFrame(rows); print(r.to_string(index=False)); r.to_csv(OUT / "grasp_ours_pertask.csv", index=False)

if stage in ("all", "2"):
    print("\n===== [2] 파지 정렬: latent 자체에 신호가 있는가 (닫힌 식 평균차 탐침, 학습 없음) =====")
    print("  과제 안 = 평가하는 (실패,성공) 쌍을 둘 다 빼고 구한 그 과제의 평균차 방향.  이전 = 다른 과제들의 평균차 방향 평균.")
    L = {}
    for key in set(zip(S.task, S.init)): L[key] = np.load(X[key])["suf_mean"].astype(np.float32)
    A = np.concatenate(list(L.values())); mu, sd = A.mean(0), A.std(0) + 1e-6
    def lpo(Zf, Zs, kf, ks):
        nf, ns = len(Zf), len(Zs); Sf, Ss = Zf.sum(0), Zs.sum(0); G = Zf @ Zs.T
        pf = ((Zf @ Sf - (Zf * Zf).sum(1)) / (nf - 1))[:, None] - ((Zf @ Ss)[:, None] - G) / (ns - 1)
        ps = ((Zs @ Sf)[None, :] - G) / (nf - 1) - ((Zs @ Ss - (Zs * Zs).sum(1)) / (ns - 1))[None, :]
        w = (pf > ps) + 0.5 * (pf == ps); same = kf[:, None] == ks[None, :]
        return w.sum(), w.size, (w * same).sum(), same.sum()
    def probe(g, perm=None):
        tot = np.zeros(4); per = {}; M = {}
        for t, h in g.groupby("task"):
            Z = np.stack([(L[(t, i)][k] - mu) / sd for i, k in zip(h.init, h.k)]); y = h.y.values.copy(); kk = h.k.values
            if perm is not None: y = perm.permutation(y)
            if (y == 1).sum() >= 3 and (y == 0).sum() >= 3: M[t] = (Z, y, kk)
        diff = {t: (Z[y == 1].mean(0) - Z[y == 0].mean(0)) for t, (Z, y, kk) in M.items()}; tr_n = tr_d = 0.0
        for t, (Z, y, kk) in M.items():
            r_ = np.array(lpo(Z[y == 1], Z[y == 0], kk[y == 1], kk[y == 0])); tot += r_
            oth = np.mean([v / np.linalg.norm(v) for u, v in diff.items() if u != t], 0); s = Z @ oth
            a_tr = auc(s[y == 1], s[y == 0]); n_ = (y == 1).sum() * (y == 0).sum(); tr_n += a_tr * n_; tr_d += n_
            per[t] = (r_[0] / r_[1], a_tr, int((y == 1).sum()), int((y == 0).sum()))
        return tot[0] / tot[1], (tot[2] / tot[3] if tot[3] else np.nan), tr_n / tr_d, per, len(M)
    rows = []; keep = {}
    for d in (10, 20, 30):
        for lab, lim in (("전체", -1), (">=20", 20), (">=40", 40), (">=60", 60)):
            g = S[(S.d == d) & ((S.y == 0) | (S.rem >= lim))]
            a_in, a_same, a_tr, per, nt = probe(g); pr = np.random.default_rng(1); nul = np.array([probe(g, pr)[:3] for _ in range(100)], float)
            rows.append(dict(파지후=d, 놓침까지=lab, 실패_성공=nfs(g), 과제수=nt, 과제안=f"{a_in:.3f}", 과제안_귀무95=f"[{np.percentile(nul[:,0],2.5):.2f},{np.percentile(nul[:,0],97.5):.2f}]",
                             과제안_같은호출=f"{a_same:.3f}", 같은호출_귀무95=f"[{np.nanpercentile(nul[:,1],2.5):.2f},{np.nanpercentile(nul[:,1],97.5):.2f}]",
                             이전방향=f"{a_tr:.3f}", 이전_귀무95=f"[{np.percentile(nul[:,2],2.5):.2f},{np.percentile(nul[:,2],97.5):.2f}]", Ours=f"{pair(g[g.task.isin(per)])[0]:.3f}"))
            if lab == ">=20": keep[d] = per
    r = pd.DataFrame(rows); print(r.to_string(index=False)); r.to_csv(OUT / "grasp_latent_probe.csv", index=False)
    print("\n[과제별, 파지 후 20스텝, 놓침까지 >=20]  과제안 / 이전방향 / Ours (실패/성공)")
    g = S[(S.d == 20) & ((S.y == 0) | (S.rem >= 20))]
    print(pd.DataFrame([dict(task=t.replace("libero_", ""), 실패=v[2], 성공=v[3], 과제안=round(v[0], 2), 이전방향=round(v[1], 2), Ours=round(pair(g[g.task == t])[0], 2)) for t, v in keep[20].items()]).to_string(index=False))

if stage in ("all", "3"):
    print("\n===== [3] 파지 정렬: 시뮬레이터 접촉·파지 물리량 (진단용; 값이 클수록 실패면 >0.5) =====")
    rows = []
    for col in ["score"] + PH:
        row = dict(물리량="Ours 점수" if col == "score" else PHN[col])
        for d in (10, 20, 30):
            g = S[(S.d == d) & ((S.y == 0) | (S.rem >= 20))]; row[f"파지후{d}"] = cell(g, col, B=200)
        g = S[(S.d == 20) & ((S.y == 0) | (S.rem >= 20))]; row["같은호출(20)"] = cell(g, col, ("task", "k"), B=200)
        per = [pair(h, col)[0] for t, h in g.groupby("task") if (h.y == 1).sum() >= 5 and (h.y == 0).sum() >= 5]; row["과제별범위(20)"] = f"{np.nanmin(per):.2f}~{np.nanmax(per):.2f} ({len(per)}과제)"
        rows.append(row)
    r = pd.DataFrame(rows); print(r.to_string(index=False)); r.to_csv(OUT / "grasp_physics_aligned.csv", index=False)

if stage in ("all", "4"):
    print("\n===== [4] 놓침 정렬: 신호가 놓침 직전에 나타나는가 (양성 = 놓침까지 남은 스텝이 그 칸인 실패 호출, 음성 = 같은 과제·같은 호출 번호에서 잡고 있는 성공) =====")
    H_ = S.copy(); bins = [(1, 10), (11, 20), (21, 40), (41, 60), (61, 1000)]; rows = []
    cols = ["score", "opening", "open_d", "slip", "tilt_d", "flick", "sup_touch", "other_touch", "lift", "eef_z", "eef_speed"]
    for lo_, hi_ in bins:
        g = H_[(H_.y == 0) | H_.rem.between(lo_, hi_)]
        row = dict(놓침까지=f"{lo_}~{hi_ if hi_ < 1000 else ''}", 실패ep=g[g.y == 1].drop_duplicates(["task", "init"]).shape[0], 쌍=pair(g, strata=("task", "k"))[1])
        for col in cols: row["Ours" if col == "score" else PHN[col]] = cell(g, col, ("task", "k"), B=150)
        rows.append(row)
    r = pd.DataFrame(rows); print(r.T.to_string(header=False)); r.to_csv(OUT / "grasp_release_aligned.csv", index=False)
    print("\n[놓친 뒤] 양성 = 놓친 뒤 그 칸의 실패 호출(다시 잡지 않은 상태 포함 전부), 음성 = 같은 과제·같은 호출 번호에 살아 있는 성공 전부")
    P_ = C[(C.y == 1) & (C.c >= C.t_rel)].assign(after=lambda x: x.c - x.t_rel); N_ = C[C.y == 0]; rows = []
    for lo_, hi_ in ((0, 9), (10, 19), (20, 39), (40, 79)):
        g = pd.concat([P_[P_.after.between(lo_, hi_)], N_]); rows.append(dict(놓친뒤=f"{lo_}~{hi_}", 실패ep=g[g.y == 1].drop_duplicates(["task", "init"]).shape[0], Ours=cell(g, "score", ("task", "k"), B=150)))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n[놓는 방식별, 놓침 전 1~20스텝] Ours / 벌어짐 변화 / 상대위치 변화")
    K = pd.read_csv(OUT / "grasp_release_kind.csv")[["task", "init", "kind"]] if (OUT / "grasp_release_kind.csv").exists() else None
    if K is not None:
        Hk = H_.merge(K, on=["task", "init"], how="left")
        for kd in ("그리퍼를 열어 놓음", "닫힌 채 빠짐"):
            for lo_, hi_ in ((1, 20), (21, 60)):
                g = Hk[(Hk.y == 0) | ((Hk.kind == kd) & Hk.rem.between(lo_, hi_))]
                print(f"  {kd:12s} 놓침까지 {lo_}~{hi_}: 실패 {g[g.y==1].drop_duplicates(['task','init']).shape[0]}  Ours {cell(g,'score',('task','k'),B=150)}  벌어짐변화 {cell(g,'open_d',('task','k'),B=150)}  상대위치 {cell(g,'slip',('task','k'),B=150)}")
