"""유형별 실패 위험을 사건 전에 예측할 수 있는가. 20-task LOTO, 같은 과제·같은 리드(사건까지 남은 스텝) 쌍 AUROC. 출력 results_types/.
점수: Ours(기존 최종 실패 LOTO 점수) / 호출 번호 / 유형별 latent 헤드(LOTO, Ours 와 같은 설정, 그 유형의 표본만으로 학습) /
      고유감각 헤드(그리퍼 벌어짐·손 높이·손 속도: 실행 중 관측 가능) / [진단] 특권 물리 헤드(손-물체 상대위치·거리·기울기·들림 + 고유감각).
헤드 설정·arm 은 실행 전에 고정. 평가 과제는 학습·표준화에 들어가지 않는다.
"""
import os, sys
from pathlib import Path
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"): sys.path.insert(0, str(p))
import pre_improve as PI
OUT = HERE / "results_types"; dev = "cuda" if torch.cuda.is_available() else "cpu"; rng = np.random.default_rng(0); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
A = pd.read_csv(OUT / "anchors.csv"); S = pd.read_csv(OUT / "samples.csv")
Z = np.load(HERE / "results_actinfo/features.npz"); rowmap = {}
ep_task, ep_init = Z["task"], Z["init"]
for i, (e, k) in enumerate(zip(Z["ep"], Z["k"])): rowmap[(ep_task[e], int(ep_init[e]), int(k))] = i
S["row"] = [rowmap[(t, i, k)] for t, i, k in zip(S.task, S.init, S.k)]
LO = pd.read_csv(HERE / "results_diag/loto1000_scores.csv")[["task", "init", "k", "score"]].rename(columns={"score": "Ours"}); S = S.merge(LO, on=["task", "init", "k"])
S["clock"] = S.k.astype(float)
first = A[A.type == "grasp"].sort_values("t").groupby(["task", "init"]).aid.first(); S["first_grasp"] = S.set_index(["task", "init"]).index.map(first).values == S.aid.values
POS = {"grasp": {"빈손", "닫는중이탈"}, "drop": {"이탈"}, "place": {"잘못놓음"}}; NEG = {"grasp": {"정상파지"}, "drop": {"정상"}, "place": {"정상"}}
S["y"] = [1 if r in POS[t] else (0 if r in NEG[t] else -1) for t, r in zip(S.type, S.result)]
S["lb"] = np.where(S.type == "drop", np.nan, np.minimum(np.ceil(S.lead.fillna(0) / 10) * 10, 60))
S["db"] = np.where(S.type == "drop", np.minimum(np.ceil(S.since.fillna(0) / 10).clip(1) * 10, 60), np.nan)
S["rem"] = np.where(S.type == "drop", S.r - S.c, np.nan)
PF = ["p_open", "p_z", "p_vx", "p_vy", "p_vz"]; FF = ["f_dx", "f_dy", "f_dz", "f_dist", "f_tilt", "f_lift"] + PF
suf = Z["suf"]

def heads(T):
    out = {c: np.full(len(T), np.nan) for c in ("H_latent", "H_proprio", "H_phys")}; leak = 0
    use = (T.y >= 0).values & ((T.type == "drop") | (T.lead <= 60)).values
    for t in sorted(T.task.unique()):
        tr, te = use & (T.task != t).values, (T.task == t).values
        leak += t in set(T.task[tr])
        for c, X in (("H_latent", suf[T.row.values]), ("H_proprio", T[PF].values.astype(np.float32)), ("H_phys", T[FF].values.astype(np.float32))):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            net = PI.fit_linear(((X[tr] - mu) / sd).astype(np.float32), T.y.values[tr].astype(np.float32), np.ones(tr.sum(), np.float32), 1.0, 0, dev)
            with torch.no_grad(): out[c][te] = net(torch.from_numpy(((X[te] - mu) / sd).astype(np.float32)).to(dev))[:, 0].cpu().numpy()
    return out, leak
cache = OUT / "scores.csv"
if not cache.exists():
    parts = []
    for ty in ("grasp", "drop", "place"):
        T = S[S.type == ty].reset_index(drop=True); h, lk = heads(T); print(f"[누수 점검] {ty}: 평가 과제가 학습에 포함 {lk}건", flush=True)
        parts.append(T.assign(**h))
    pd.concat(parts).to_csv(cache, index=False)
D = pd.read_csv(cache); COLS = ["Ours", "H_latent", "H_proprio", "H_phys", "clock"]
NM = dict(Ours="Ours(최종실패)", H_latent="유형별 latent 헤드", H_proprio="고유감각 헤드", H_phys="[진단] 특권 물리 헤드", clock="호출 번호")

def auc(p, n):
    return ((p[:, None] > n[None, :]).sum() + .5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))
def pair(g, strata):
    num = np.zeros(len(COLS)); den = 0
    for _, h in g.groupby(strata):
        p, n = h[h.y == 1][COLS].values, h[h.y == 0][COLS].values
        if len(p) and len(n):
            for j in range(len(COLS)): num[j] += auc(p[:, j], n[:, j]) * len(p) * len(n)
            den += len(p) * len(n)
    return num / max(den, 1), den
def boot(g, strata, B=150):
    eps = g.groupby("task").init.unique(); idx = {k: h for k, h in g.groupby(["task", "init"])}; bs = []
    for _ in range(B):
        parts = []
        for t, ii in eps.items():
            for m, i in enumerate(rng.choice(ii, len(ii))): parts.append(idx[(t, i)].assign(init=-1 - m))
        bs.append(pair(pd.concat(parts), strata)[0])
    bs = np.array(bs); return np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
def table(g, strata, buckets, bcol, title, fname):
    rows = []
    for b in buckets:
        h = g[(g[bcol] == b) | (g.y == 0)] if bcol == "posrem" else g[g[bcol] == b]
        a, n = pair(h, strata)
        if n < 30: rows.append(dict(구간=b, 쌍=n)); continue
        lo, hi = boot(h, strata); r = dict(구간=b, 양성ep=h[h.y == 1].groupby(["task", "init"]).ngroups, 음성ep=h[h.y == 0].groupby(["task", "init"]).ngroups, 쌍=n)
        for j, c in enumerate(COLS): r[NM[c]] = f"{a[j]:.2f} [{lo[j]:.2f},{hi[j]:.2f}]"
        rows.append(r)
    R = pd.DataFrame(rows); print(f"\n===== {title} ====="); print(R.to_string(index=False)); R.to_csv(OUT / fname, index=False); return R

G = D[(D.type == "grasp") & (D.y >= 0)]
table(G, ["task", "lb"], [10, 20, 30, 40, 50], "lb", "헛파지 (빈손+닫는중이탈 vs 정상파지), 닫힘 명령까지 남은 스텝별, 같은 과제·같은 리드 쌍", "grasp_by_lead.csv")
table(G[G.first_grasp], ["task", "lb"], [10, 20, 30, 40, 50], "lb", "헛파지, 에피소드의 첫 파지 시도만", "grasp_first_by_lead.csv")
table(G, ["task", "lb", "k"], [10, 20, 30], "lb", "헛파지, 같은 과제·리드·호출 번호 쌍 (호출 시점 통제)", "grasp_by_lead_samecall.csv")
Gs = D[(D.type == "grasp") & D.result.isin(["빈손", "닫는중이탈", "정상파지", "접촉만"])].assign(y=lambda x: (x.result != "정상파지").astype(int))
table(Gs, ["task", "lb"], [10, 20, 30], "lb", "[민감도] 헛파지에 '접촉만(못 듦)' 포함", "grasp_sens_by_lead.csv")
Dd = D[(D.type == "drop") & (D.y >= 0)].copy(); Dd["posrem"] = np.where(Dd.y == 1, pd.cut(Dd.rem, [0, 10, 20, 40, 1000], labels=["1~10", "11~20", "21~40", "41+"]).astype(str), "neg")
table(Dd, ["task", "db"], ["1~10", "11~20", "21~40", "41+"], "posrem", "파지 후 이탈 (양성: 이탈까지 남은 스텝별 / 음성: 정상 파지 구간 전체), 같은 과제·같은 파지 경과 쌍", "drop_by_rem.csv")
P_ = D[(D.type == "place") & (D.y >= 0)]
table(P_, ["task", "lb"], [10, 20, 30, 40, 50], "lb", "잘못 놓음 vs 정상 내려놓기, 열림 명령까지 남은 스텝별, 같은 과제·같은 리드 쌍", "place_by_lead.csv")
table(P_, ["task", "lb", "k"], [10, 20, 30], "lb", "잘못 놓음, 같은 과제·리드·호출 번호 쌍", "place_by_lead_samecall.csv")

print("\n===== 과제별 (리드 10~20 스텝 합산, 양성·음성 anchor 각 5개 이상): 유형별 latent 헤드 / Ours / 고유감각 / [진단] 물리 =====")
rows = []
for ty, g in (("헛파지", G[G.lb.isin([10, 20])]), ("이탈", Dd[(Dd.y == 0) | Dd.posrem.isin(["1~10", "11~20", "21~40"])]), ("잘못놓음", P_[P_.lb.isin([10, 20])])):
    for t, h in g.groupby("task"):
        npos, nneg = h[h.y == 1].aid.nunique(), h[h.y == 0].aid.nunique()
        if npos < 5 or nneg < 5: continue
        st_ = ["task", "lb"] if ty != "이탈" else ["task", "db"]; a, n = pair(h, st_); lo, hi = boot(h, st_, 150)
        rows.append(dict(유형=ty, task=t.replace("libero_", ""), 양성=npos, 음성=nneg, latent헤드=f"{a[1]:.2f} [{lo[1]:.2f},{hi[1]:.2f}]", Ours=f"{a[0]:.2f}", 고유감각=f"{a[2]:.2f}", 물리=f"{a[3]:.2f}"))
R = pd.DataFrame(rows); print(R.to_string(index=False)); R.to_csv(OUT / "pertask.csv", index=False)

print("\n===== 사건과 최종 실패의 관계 (과제 안: 그 사건이 있는 에피소드 vs 없는 에피소드의 최종 실패율) =====")
ep = A.groupby(["task", "init"]).success.first().rename("succ").reset_index()
for ty, lab in (("grasp", {"빈손", "닫는중이탈"}), ("drop", {"이탈"}), ("place", {"잘못놓음"})):
    has = A[(A.type == ty) & A.result.isin(lab)].groupby(["task", "init"]).size().rename("n").reset_index()
    m = ep.merge(has, how="left").fillna({"n": 0}); m["has"] = m.n > 0; d1 = []
    for t, h in m.groupby("task"):
        a_, b_ = h[h.has], h[~h.has]
        if len(a_) >= 3 and len(b_) >= 3: d1.append((1 - a_.succ.mean()) - (1 - b_.succ.mean()))
    print(f"{ty:6s}: 사건 있는 ep {int(m.has.sum())} (성공 ep 중 {int(m[m.succ==1].has.sum())}/{int((m.succ==1).sum())}, 실패 ep 중 {int(m[m.succ==0].has.sum())}/{int((m.succ==0).sum())}), "
          f"에피소드당 평균 {m[m.has].n.mean():.1f}회, 과제 안 최종 실패율 차 {np.mean(d1):+.2f} ({len(d1)}과제)")
