"""과제별 성능 차이 원인·사전 예측 여부·Ours 가 쓰는 정보 진단 (1,000 에피소드 LOTO 점수).
학습 없음, 수집 없음, 기존 파일 수정 없음. 입력: results_diag/loto1000_scores.csv + 저장된 npz.
상태 변수(파지·사건)는 전부 호출 시점(10k 스텝) **이하** 정보로만 판정한다. 최종 라벨은 에피소드 종료 결과.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import diagnose as D, diag_target as DT, diag_types as TY
OUT = D.OUT; rng = np.random.default_rng(0); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
ROOTS = (HERE / "data/stage2_A", HERE / "data/stage3_A")
KE = (3, 5, 6)            # 성공이 전부 살아 있는 구간 (30~60 스텝)
KL = (7, 8)               # 일부 성공이 끝난 구간
FOCUS = ("libero_goal/t6", "libero_spatial/t0", "libero_goal/t2", "libero_spatial/t9", "libero_spatial/t4", "libero_object/t4", "libero_object/t0", "libero_10/t2")
ff = lambda x: f"{x:.3f}"

def severe(ev):
    parts = []
    for c, dd in (("C1_grasp_empty_close", 30), ("C4_object_tipped", 10), ("C3_nontarget_contact", 10)):
        e = ev[(ev.cond == c) & (ev.dur >= dd)].copy(); e["t"] = e.step + dd; e["kind"] = c[:2]; parts.append(e)
    e = ev[(ev.cond == "C6_joint_limit") & (ev.nth == 2)].copy(); e["t"] = e.step + 3; e["kind"] = "C6"; parts.append(e)
    a = pd.concat(parts).sort_values("t").groupby(["task", "init"]).first().reset_index()
    return a[["task", "init", "t", "kind"]].rename(columns={"t": "t_sev", "kind": "sev_kind"})

# ------------------------------------------------------------ 에피소드·호출 단위 표 (캐시)
cp, cc = OUT / "why_episodes.csv", OUT / "why_calls.csv"
if cp.exists() and cc.exists():
    ep, calls = pd.read_csv(cp), pd.read_csv(cc)
else:
    eps = [e for r in ROOTS for e in D.index(r)]
    ev = pd.DataFrame([x for e in eps for x in DT.episode_events(e)]); ev.to_csv(OUT / "why_events_all.csv", index=False)
    pg = pd.DataFrame([TY.progress(e) for e in eps])
    def stage(r):
        if pd.isna(r.first_hold): return "못잡음"
        if not pd.isna(r.lost) and not r.hold_end: return "잡았다놓침"
        return "잡은채미완료" if r.fail else "성공"
    pg["first_hold"] = pd.to_numeric(pg.first_hold, errors="coerce"); pg["lost"] = pd.to_numeric(pg.lost, errors="coerce")
    pg["stage"] = pg.apply(stage, axis=1)
    c1 = ev[(ev.cond == "C1_grasp_empty_close") & (ev.nth == 1)][["task", "init", "step"]].rename(columns={"step": "t_c1"})
    ep = pg.merge(severe(ev), how="left").merge(c1, how="left")
    rows = []
    for e in eps:
        F = D.phys(e)
        for k in range(len(F["clock"])):
            rows.append(dict(task=e["task"], init=e["init"], k=k, **{n: float(v[k]) for n, v in F.items() if n not in ("clock", "ep_len")}))
    calls = pd.DataFrame(rows); ep.to_csv(cp, index=False); calls.to_csv(cc, index=False)

sc = pd.read_csv(OUT / "loto1000_scores.csv")
d = sc.merge(ep[["task", "init", "stage", "first_hold", "lost", "t_sev", "sev_kind", "n_steps"]]).merge(calls, on=["task", "init", "k"])
d["t"] = 10 * d.k
d["ever"] = (d.first_hold <= d.t).astype(int); d["lostby"] = (d.lost <= d.t).astype(int); d["sevby"] = (d.t_sev <= d.t).astype(int)
d["gstate"] = np.where(d.ever == 0, 0, np.where(d.lostby == 1, 2, 1))      # 0 아직 못잡음 / 1 잡은 적 있고 유지 / 2 놓침
d["nohold"] = 1 - d.ever
cnt = ep.groupby("task").fail.agg(fail="sum", n="size"); cnt["succ"] = cnt.n - cnt.fail; cnt["m"] = cnt[["fail", "succ"]].min(1)
EV = list(cnt[cnt.m >= 10].index)

def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    return ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))

def pair(g, col="score", strata=("task", "k")):
    """같은 (strata) 칸 안의 (실패, 성공) 쌍만 센다. -> (AUROC, 쌍 수)"""
    num = den = 0.0
    for _, h in g.groupby(list(strata)):
        p, n = h[h.y == 1][col].values, h[h.y == 0][col].values
        if len(p) and len(n): num += auc(p, n) * len(p) * len(n); den += len(p) * len(n)
    return (num / den if den else np.nan), int(den)

def boot(g, fn, B=200):
    """에피소드 단위 부트스트랩 (과제×라벨 안에서 재추출)."""
    g = g.copy(); g["eid"] = g.task + "#" + g.init.astype(str)
    idx = {e: h for e, h in g.groupby("eid")}; grp = g.drop_duplicates("eid").groupby(["task", "y"]).eid.apply(list)
    bs = []
    for _ in range(B):
        parts = []
        for ids in grp:
            for j, e in enumerate(rng.choice(ids, len(ids))): parts.append(idx[e].assign(init=10000 + len(parts)))
        v = fn(pd.concat(parts)); bs.append(v)
    bs = np.array(bs, float); return np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)

def cell(a, lo=None, hi=None, n=None):
    s = "—" if not np.isfinite(a) else f"{a:.2f}"
    if lo is not None and np.isfinite(a): s += f" [{lo:.2f},{hi:.2f}]"
    if n is not None: s += f" ({n})"
    return s

def pc(g, st=("task", "k")):
    a, n = pair(g, strata=st); return cell(a, n=n)

stage = sys.argv[1] if len(sys.argv) > 1 else "all"

# ============================================================ 1. 과제별 구성·시점
if stage in ("all", "1"):
    print("\n===== [1-a] 과제별 실패 유형, 첫 파지·놓침·심각 사건 시점 (중앙값, 스텝) =====")
    rows = []
    for t in sorted(cnt.index):
        g = ep[ep.task == t]; f, s = g[g.fail == 1], g[g.fail == 0]
        a6 = pair(d[(d.task == t) & d.k.isin(KE)])[0] if cnt.m[t] >= 3 else np.nan
        rows.append(dict(task=t.replace("libero_", ""), F=len(f), S=len(s), AUROC_30_60=a6,
                         못잡음=(f.stage == "못잡음").sum(), 놓침=(f.stage == "잡았다놓침").sum(), 미완료=(f.stage == "잡은채미완료").sum(),
                         첫파지_S=s.first_hold.median(), 첫파지_F=f.first_hold.median(), 놓침시점_F=f.lost.median(),
                         S중_놓침기록=s.lost.notna().mean(), 심각사건_S=s.t_sev.notna().mean(), 심각사건_F=f.t_sev.notna().mean(),
                         심각시점_F=f.t_sev.median(), 성공길이=s.n_steps.median(), 성공길이_q10=s.n_steps.quantile(.1)))
    r = pd.DataFrame(rows); r.to_csv(OUT / "why_task_profile.csv", index=False); print(r.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n===== [1-b] 실패 유형별 AUROC (그 유형의 실패 vs 같은 과제·같은 호출의 성공; 20과제 쌍 합산) =====")
    rows = []
    for st in ("못잡음", "잡았다놓침", "잡은채미완료"):
        row = dict(유형=st, 실패ep=int((ep.stage == st).sum()), 과제수=ep[ep.stage == st].task.nunique())
        for nm, ks in (("30-60", KE), ("70-80", KL), ("100-150", (10, 12, 15))):
            g = d[d.k.isin(ks) & ((d.y == 0) | (d.stage == st))]; a, n = pair(g)
            lo, hi = boot(g, lambda x: pair(x)[0], 150); row[nm] = cell(a, lo, hi)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n===== [1-c] 중점 과제의 호출별 상태 (F/S: 실패/성공) =====")
    for t in FOCUS[:4]:
        rows = []
        for k in (1, 3, 5, 6, 7, 8, 10, 12, 15):
            g = d[(d.task == t) & (d.k == k)]; p, n = g[g.y == 1], g[g.y == 0]
            if len(p) < 1 or len(n) < 1: continue
            rows.append(dict(스텝=10 * k, F=len(p), S=len(n), AUROC=auc(p.score, n.score) if min(len(p), len(n)) >= 3 else np.nan,
                             점수F=p.score.mean(), 점수S=n.score.mean(), 잡음F=p.ever.mean(), 잡음S=n.ever.mean(), 놓침F=p.lostby.mean(), 놓침S=n.lostby.mean(),
                             심각F=p.sevby.mean(), 심각S=n.sevby.mean(), 목표거리F=p.dist_goal.mean(), 목표거리S=n.dist_goal.mean(), 높이F=p.eef_z.mean(), 높이S=n.eef_z.mean()))
        print(f"\n--- {t}  (실패 {cnt.fail[t]} / 성공 {cnt.succ[t]}; 실패 유형 {ep[(ep.task==t)&(ep.fail==1)].stage.value_counts().to_dict()})")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# ============================================================ 2. 사건 전/후
if stage in ("all", "2"):
    # 실패 관련 사건 시점: 심각 사건(온라인 판정 가능)과 놓침 중 이른 것. 없는 에피소드는 만들지 않는다.
    d["t_evt"] = d[["t_sev", "lost"]].min(axis=1)
    e2 = ep.assign(t_evt=ep[["t_sev", "lost"]].min(axis=1))
    print("\n===== [2-a] 사건 시점 분포 =====")
    print(f"실패 589 중 사건 있음 {int(e2[e2.fail==1].t_evt.notna().sum())}, 성공 411 중 사건 있음 {int(e2[e2.fail==0].t_evt.notna().sum())} "
          f"(성공에서도 발생). 실패의 사건 시점 4분위 {e2[e2.fail==1].t_evt.quantile([.25,.5,.75]).round(0).tolist()}")
    print("\n===== [2-b] 사건 전/후 AUROC (양성 = 그 조건의 실패, 음성 = 같은 과제·같은 호출에 살아 있는 성공 전부) =====")
    def tab(g0, ks, label):
        row = dict(구간=label)
        for nm, m in (("전체 실패", g0.y == 1), ("사건 전(여유>=20)", (g0.y == 1) & (g0.t_evt - g0.t >= 20)), ("사건 후", (g0.y == 1) & (g0.t_evt <= g0.t)), ("사건 없는 실패", (g0.y == 1) & g0.t_evt.isna())):
            g = g0[g0.k.isin(ks) & ((g0.y == 0) | m)]; a, n = pair(g)
            if n < 30: row[nm] = f"— (쌍 {n})"; continue
            lo, hi = boot(g, lambda x: pair(x)[0], 150); row[nm] = cell(a, lo, hi)
            if nm.startswith("사건 전"): row["남은스텝_중앙"] = (g[g.y == 1].t_evt - g[g.y == 1].t).median()
        return row
    rows = [tab(d, (k,), f"{10*k}스텝") for k in (1, 3, 5, 6, 7, 8)] + [tab(d, KE, "30~60 합")]
    print("[20과제 쌍 합산]"); print(pd.DataFrame(rows).to_string(index=False))
    rows = []
    for t in EV:
        r_ = tab(d[d.task == t], KE, t.replace("libero_", "")); rows.append(r_)
    print("\n[평가 가능 8과제, 30~60스텝 합]"); r = pd.DataFrame(rows); print(r.to_string(index=False)); r.to_csv(OUT / "why_pre_post_event.csv", index=False)

    print("\n===== [2-c] 실패 에피소드 분류 (기술 통계; 기준 = 같은 과제·같은 호출 성공 점수의 80백분위 초과, 사전 고정·최적화 안 함) =====")
    q = d[d.y == 0].groupby(["task", "k"]).score.agg(q80=lambda x: np.quantile(x, .8), nS="size").reset_index()
    m = d.merge(q, on=["task", "k"]); m = m[(m.nS >= 5) & (m.k >= 1)]; m["hit"] = m.score > m.q80
    rows = []
    for (t, i), g in m[m.y == 1].groupby(["task", "init"]):
        te = g.t_evt.iloc[0]; h = g[g.hit]
        if np.isnan(te): cat = "사건없음_예측됨" if len(h) else "사건없음_못함"; lead = np.nan
        else:
            pre = h[h.t < te]
            cat = "사건전_예측" if len(pre) else ("사건후에만" if len(h) else "끝까지못함"); lead = te - pre.t.min() if len(pre) else np.nan
        rows.append(dict(task=t, init=i, cat=cat, lead=lead, t_evt=te, stage=g.stage.iloc[0]))
    c = pd.DataFrame(rows); c.to_csv(OUT / "why_episode_category.csv", index=False)
    x = pd.crosstab(c.task.str.replace("libero_", ""), c.cat); x["n"] = x.sum(1); print(x.to_string())
    tot = c.cat.value_counts(); print("\n전체:", {k: f"{v} ({v/len(c):.2f})" for k, v in tot.items()})
    # 기준선: 같은 규칙을 성공 에피소드에 적용했을 때(자기 제외 백분위) 호출 1..6 중 한 번이라도 넘는 비율
    fa = []
    for (t, k), g in d[(d.y == 0) & d.k.between(1, 6)].groupby(["task", "k"]):
        v = g.score.values
        if len(v) < 6: continue
        for j, i in enumerate(g.init.values): fa.append((t, i, v[j] > np.quantile(np.delete(v, j), .8)))
    fa = pd.DataFrame(fa, columns=["task", "init", "hit"]).groupby(["task", "init"]).hit.any()
    pre6 = m[(m.y == 1) & m.k.between(1, 6)].groupby(["task", "init"]).hit.any()
    print(f"참고(같은 규칙, 호출 1~6 중 한 번이라도 초과): 성공 {fa.mean():.3f}  실패 {pre6.mean():.3f}  -> 이 차이가 실제 식별력")
    le = c[c.cat == "사건전_예측"].lead
    print(f"사건 전 예측된 {len(le)}개의 '첫 초과 ~ 사건' 여유: 중앙 {le.median():.0f} 스텝, 4분위 {le.quantile(.25):.0f}/{le.quantile(.75):.0f}")
    print(pd.crosstab(c.stage, c.cat).to_string())

# ============================================================ 3. 무엇을 학습했나
if stage in ("all", "3"):
    g6 = d[d.k.isin(KE)]
    print("\n===== [3-a] 단순 대조 점수 vs Ours (30~60스텝, 20과제 쌍 합산 / 8과제 평균) =====")
    rows = []
    cand = [("Ours", "score", 1), ("아직 못잡음", "nohold", 1), ("심각사건 발생", "sevby", 1), ("목표물까지 거리", "dist_goal", 1), ("그리퍼 높이", "eef_z", -1), ("그리퍼 열림", "opening", 1),
            ("목표물 이동량", "disp_goal", -1), ("손 속도", "eef_speed", -1), ("관절여유 최소", "jm_min", -1)]
    for nm, col, sgn in cand:
        h = g6.assign(v=sgn * g6[col]); a, n = pair(h, "v"); lo, hi = boot(h, lambda x: pair(x, "v")[0], 100)
        per = [pair(h[h.task == t], "v")[0] for t in EV]
        rows.append(dict(점수=nm, 부호="높을수록 실패" if sgn > 0 else "낮을수록 실패", 쌍AUROC=cell(a, lo, hi), 과제평균_8=np.mean(per), 최소=np.min(per), 최대=np.max(per),
                         **{t.replace("libero_", ""): round(v, 2) for t, v in zip(EV, per)}))
    r = pd.DataFrame(rows); print(r.to_string(index=False, float_format=lambda x: f"{x:.2f}")); r.to_csv(OUT / "why_proxy.csv", index=False)

    print("\n===== [3-b] 같은 상태끼리만 비교한 Ours (파지 상태·심각 사건 여부가 같은 쌍만) =====")
    rows = []
    for nm, ks in (("30-60", KE), ("70-80", KL)):
        g = d[d.k.isin(ks)]
        for lab, st in (("통제 없음", ("task", "k")), ("파지 상태 같음", ("task", "k", "gstate")), ("파지+심각사건 같음", ("task", "k", "gstate", "sevby"))):
            a, n = pair(g, strata=st); lo, hi = boot(g, lambda x: pair(x, strata=st)[0], 150); rows.append(dict(구간=nm, 비교=lab, AUROC=cell(a, lo, hi), 쌍수=n))
        for s_, lab in ((0, "둘 다 아직 못잡음"), (1, "둘 다 잡고 있음")):
            h = g[g.gstate == s_]; a, n = pair(h); lo, hi = boot(h, lambda x: pair(x)[0], 150); rows.append(dict(구간=nm, 비교=lab, AUROC=cell(a, lo, hi), 쌍수=n))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n[과제별, 30~60스텝] 통제 없음 / 파지 상태 같음 / 둘 다 못잡음 / 둘 다 잡음 (쌍 수)")
    rows = []
    for t in EV:
        g = g6[g6.task == t]; rows.append(dict(task=t.replace("libero_", ""), 통제없음=pc(g), 파지같음=pc(g, ("task", "k", "gstate")),
                                              둘다못잡음=pc(g[g.gstate == 0]), 둘다잡음=pc(g[g.gstate == 1])))
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n===== [3-c] 결과를 고정했을 때 상태가 점수를 움직이는가 (같은 과제·호출·같은 최종결과 안에서) =====")
    for lab, col in (("아직 못잡음 > 잡음", "nohold"), ("심각사건 발생 > 미발생", "sevby")):
        for yy, nm in ((0, "성공끼리"), (1, "실패끼리")):
            h = d[d.k.isin(KE + KL) & (d.y == yy)].copy(); h["y0"] = h.y; h["y"] = h[col]
            a, n = pair(h); lo, hi = boot(h.assign(y=h.y0), lambda x: pair(x.assign(y=x[col]))[0], 100) if False else (np.nan, np.nan)
            print(f"  {lab:22s} {nm}: P(점수가 더 높다) = {a:.3f}  (쌍 {n})")
    print("  점수와 물리량의 순위상관 (과제·호출 안에서 계산 후 평균, 30~80스텝):")
    cs = []
    for col in ("nohold", "dist_goal", "eef_z", "opening", "disp_goal", "eef_speed", "sevby"):
        v = [h[["score", col]].corr(method="spearman").iloc[0, 1] for _, h in d[d.k.isin(KE + KL)].groupby(["task", "k"]) if h[col].nunique() > 1 and len(h) >= 10]
        cs.append(f"{col} {np.nanmean(v):+.2f}")
    print("   ", ", ".join(cs))

    print("\n===== [3-d] 과제 수준: 점수가 과제 정체를 얼마나 담는가 =====")
    g = d[d.k == 6]; tm = g.groupby("task").agg(점수평균=("score", "mean"), 실패율=("y", "mean"))
    between = tm.점수평균.var(ddof=0); total = g.score.var(ddof=0)
    print(f"60스텝 점수 분산 중 과제 간 비율 {between/total:.3f}.  과제 평균 점수 vs 과제 실패율 순위상관 {tm.corr(method='spearman').iloc[0,1]:+.3f} (20과제)")
    print(f"과제를 섞은 전체 AUROC {auc(g[g.y==1].score, g[g.y==0].score):.3f}  vs  과제 안 쌍 {pair(g)[0]:.3f}   (실패율을 정답으로 준 '과제 사전확률' 점수의 전체 AUROC {auc(g[g.y==1].task.map(tm.실패율), g[g.y==0].task.map(tm.실패율)):.3f})")
    print(tm.round(2).sort_values("실패율").T.to_string())
    print("\n실행 시점: 에피소드 안에서 점수와 호출 번호의 순위상관 (호출 1~8)")
    h = d[d.k.between(1, 8) & (d.n_calls > 8)]
    rho = h.groupby(["task", "init", "y"]).apply(lambda x: np.corrcoef(x.k.rank(), x.score.rank())[0, 1]).reset_index(name="rho")
    print(f"   성공 {rho[rho.y==0].rho.mean():+.3f}  실패 {rho[rho.y==1].rho.mean():+.3f}   (같은 호출끼리만 비교하므로 AUROC 에는 영향 없음)")

# ============================================================ 4. latent 에 신호가 있는데 못 옮기는가
if stage in ("all", "4"):
    X = {}
    for r_ in ROOTS:
        for l in (r_ / "episodes.jsonl").read_text().splitlines():
            if l.strip():
                j = json.loads(l); X[(f"{j['suite']}/t{j['task']}", j["init"])] = np.load(r_ / j["npz"])["suf_mean"].astype(np.float32)
    A = np.concatenate(list(X.values())); mu, sd = A.mean(0), A.std(0) + 1e-6       # 라벨을 쓰지 않는 전체 표준화
    lab = {(r.task, r.init): r.fail for r in ep.itertuples()}
    def mat(t, k):
        ks = [(kk, v) for kk, v in X.items() if kk[0] == t and len(v) > k]
        return np.stack([(v[k] - mu) / sd for _, v in ks]), np.array([lab[kk] for kk, _ in ks])
    print("\n===== [4] 평균차 방향 탐침 (닫힌 식, 학습 없음): 과제 안 방향(에피소드 하나 빼고) vs 다른 과제들의 방향 =====")
    print("  과제 안 = 그 과제의 실패평균-성공평균(평가 에피소드 제외).  이전 = 다른 과제들의 (과제 안 실패평균-성공평균) 평균.")
    tasks = sorted(cnt.index); rows = []; norm = {}
    for k in KE + KL:
        M = {t: mat(t, k) for t in tasks}
        diff = {t: (Z[y == 1].mean(0) - Z[y == 0].mean(0)) for t, (Z, y) in M.items() if (y == 1).sum() >= 3 and (y == 0).sum() >= 3}
        for t in EV:
            Z, y = M[t]
            if (y == 1).sum() < 3 or (y == 0).sum() < 3: continue
            oth = np.mean([v / np.linalg.norm(v) for u, v in diff.items() if u != t], 0)
            s_tr = Z @ oth
            s_in = np.empty(len(Z))
            for i in range(len(Z)):
                m = np.ones(len(Z), bool); m[i] = False
                w = Z[m & (y == 1)].mean(0) - Z[m & (y == 0)].mean(0); c0 = (Z[m & (y == 1)].mean(0) + Z[m & (y == 0)].mean(0)) / 2
                s_in[i] = (Z[i] - c0) @ w
            o = d[(d.task == t) & (d.k == k)]
            rows.append(dict(task=t.replace("libero_", ""), k=k, Ours=auc(o[o.y == 1].score, o[o.y == 0].score), 이전방향=auc(s_tr[y == 1], s_tr[y == 0]), 과제안방향=auc(s_in[y == 1], s_in[y == 0]),
                             cos=float(diff[t] @ oth / np.linalg.norm(diff[t]) / np.linalg.norm(oth)), 효과크기=float(np.linalg.norm(diff[t]) / np.sqrt(Z.shape[1]))))
    r = pd.DataFrame(rows); r.to_csv(OUT / "why_probe.csv", index=False)
    for nm, ks in (("30~60스텝 평균", KE), ("70~80스텝 평균", KL)):
        print(f"\n[{nm}]"); print(r[r.k.isin(ks)].groupby("task")[["Ours", "이전방향", "과제안방향", "cos", "효과크기"]].mean().round(3).to_string())
        print("  8과제 평균:", r[r.k.isin(ks)].groupby("task")[["Ours", "이전방향", "과제안방향", "cos"]].mean().mean().round(3).to_dict())
    # 과제끼리 방향이 닮았는가
    k = 6; M = {t: mat(t, k) for t in tasks}
    diff = {t: (Z[y == 1].mean(0) - Z[y == 0].mean(0)) for t, (Z, y) in M.items() if (y == 1).sum() >= 3 and (y == 0).sum() >= 3}
    T = list(diff); C = np.array([[diff[a] @ diff[b] / np.linalg.norm(diff[a]) / np.linalg.norm(diff[b]) for b in T] for a in T])
    cdf = pd.DataFrame(C, index=[t.replace("libero_", "") for t in T], columns=[t.replace("libero_", "") for t in T]); cdf.to_csv(OUT / "why_direction_cos.csv")
    print("\n[60스텝] 과제 쌍별 실패 방향 코사인 (성공·실패 3개 이상인 과제):"); print(cdf.round(2).to_string())
    off = C[~np.eye(len(T), dtype=bool)]; print(f"  비대각 평균 {off.mean():+.3f}, 음수 비율 {np.mean(off < 0):.2f}")
