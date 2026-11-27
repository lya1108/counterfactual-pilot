"""실험 2. 잘못 놓음 vs 정상 내려놓기: latent 로 구분되는가. 출력 results_detect/place_*.
양성: 정정 정의의 잘못 놓음 65 (실패 에피소드의 첫 놓음, 그리퍼를 열어 놓음, 목표 미충족).  민감도: 그리퍼 '열림' 명령 기준 wrong 전체.
음성: 정상 내려놓기 = 놓은 물체 자신의 목표 술어 충족(2목표 과제의 중간 내려놓기 포함) + 성공 에피소드의 마지막 내려놓기(terminal).
시점: pre = 열림 명령 시작 이전 마지막 호출 (그 호출이 열기를 결정), post = 물체가 손에서 떨어진 뒤 20 스텝 안 첫 호출.
점수: 기존 Ours(LOTO) / 호출 번호 / latent 선형 헤드 LOTO (Ours 와 같은 설정, 이 사건들로 학습, 평가 과제 제외) on pre, post, post-pre.
평가: 같은 과제 안 (양성, 음성) 쌍만. 호출 번호 맞춤(|Δk|<=2) 쌍도 따로.
"""
import os, sys, pickle
from pathlib import Path
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"): sys.path.insert(0, str(p))
import pre_improve as PI
OUT = HERE / "results_detect"; dev = "cuda" if torch.cuda.is_available() else "cpu"; rng = np.random.default_rng(0); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
C = pickle.load(open(OUT / "episodes_cache.pkl", "rb")); E = pd.read_csv(OUT / "events.csv"); LO = pd.read_csv(HERE / "results_diag/loto1000_scores.csv")
own = {(t, i): g.sort_values("k").score.values for (t, i), g in LO.groupby(["task", "init"])}
RL = pd.read_csv(HERE / "results_regrasp/release_labels.csv"); GE = pd.read_csv(HERE / "results_diag/grasp_episodes.csv"); K = pd.read_csv(HERE / "results_diag/grasp_release_kind.csv")[["task", "init", "kind"]]
ref = GE[(GE.fail == 1) & (GE.stage == "잡았다놓침")].merge(RL, on=["task", "init"]).merge(K, on=["task", "init"]); ref = ref[~ref.placed_ok & (ref.kind == "그리퍼를 열어 놓음")]
pos65 = {(r.task, r.init, int(r.t_rel)) for r in ref.itertuples()}; assert len(pos65) == 65

def calls(key, t_open, r):
    cs = C[key]["cs"]; kp = int(np.searchsorted(cs, t_open, side="left")) - 1
    kq = int(np.searchsorted(cs, r + 1, side="left")) if r is not None and not np.isnan(r) else None
    if kq is not None and (kq >= len(cs) or cs[kq] - r > 20): kq = None
    return kp, kq
rows = []
for x in E.itertuples():
    key = (x.task, x.init)
    if x.type in ("place_ok", "terminal"): y = 0
    elif x.type in ("wrong", "slip") and (x.task, x.init, int(x.r)) in pos65: y = 1
    elif x.type == "wrong": y = 2                                                 # 민감도용(명령 기준 wrong 이지만 65 에 없음)
    else: continue
    t_open = x.t_open if not pd.isna(x.t_open) else x.r
    kp, kq = calls(key, t_open, x.r)
    if kp < 0: continue
    rows.append(dict(task=x.task, init=x.init, y=y, type=x.type, r=x.r, t_open=t_open, kp=kp, kq=kq if kq is not None else -1))
D = pd.DataFrame(rows)
print("사건 수: 양성(65 기준)", int((D.y == 1).sum()), "| 정상 내려놓기", int((D.y == 0).sum()), "(중간·마지막 place_ok", int((D.type == 'place_ok').sum()), ", terminal", int((D.type == 'terminal').sum()), ") | 명령기준 wrong 추가", int((D.y == 2).sum()))
D["Ours_pre"] = [own[(t, i)][k] for t, i, k in zip(D.task, D.init, D.kp)]
D["Ours_post"] = [own[(t, i)][k] if k >= 0 else np.nan for t, i, k in zip(D.task, D.init, D.kq)]
D["clock_pre"] = D.kp.astype(float); D["clock_post"] = np.where(D.kq >= 0, D.kq, np.nan).astype(float)
Zpre = np.stack([C[(t, i)]["suf"][k] for t, i, k in zip(D.task, D.init, D.kp)])
Zpost = np.stack([C[(t, i)]["suf"][k] if k >= 0 else np.full(1024, np.nan, np.float32) for t, i, k in zip(D.task, D.init, D.kq)])
feats = dict(pre=Zpre, post=Zpost, diff=Zpost - Zpre)

def run_head(name, Z, ycol):
    out = np.full(len(D), np.nan); leak = []
    use = (D[ycol].isin([0, 1])).values & ~np.isnan(Z).any(1)
    for t in sorted(D.task.unique()):
        tr = use & (D.task != t).values; te = (D.task == t).values & ~np.isnan(Z).any(1)
        leak.append((name, t, t in set(D.task[tr]), int(tr.sum())))
        if te.sum() == 0: continue
        X = Z[tr]; mu, sd = X.mean(0), X.std(0) + 1e-6
        net = PI.fit_linear(((X - mu) / sd).astype(np.float32), D[ycol].values[tr].astype(np.float32), np.ones(tr.sum(), np.float32), 1.0, 0, dev)
        with torch.no_grad(): out[te] = net(torch.from_numpy(((Z[te] - mu) / sd).astype(np.float32)).to(dev))[:, 0].cpu().numpy()
    return out, leak
D["y65"] = D.y.where(D.y != 2, -1); D["ycmd"] = D.y.replace(2, 1)
LEAK = []
for nm, Z in feats.items():
    for yc in ("y65", "ycmd"):
        s, lk = run_head(f"{nm}_{yc}", Z, yc); D[f"H_{nm}_{yc}"] = s; LEAK += lk
L = pd.DataFrame(LEAK, columns=["head", "평가과제", "평가과제가_학습에", "학습사건"]); L.to_csv(OUT / "place_leak_check.csv", index=False)
print("[누수 점검] 평가 과제가 학습에 포함된 경우:", int(L.평가과제가_학습에.sum()), "건 (헤드×과제", len(L), ")")
D.drop(columns=[]).to_csv(OUT / "place_events_scored.csv", index=False)

def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float); return ((p[:, None] > n[None, :]).sum() + .5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))
def ap(s, y):
    o = np.argsort(-s); y = y[o]; tp = np.cumsum(y); return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())
def pair(g, col, ycol, match=False):
    num = den = 0.0
    for _, h in g.groupby("task"):
        h = h.dropna(subset=[col]); p, n = h[h[ycol] == 1], h[h[ycol] == 0]
        if not len(p) or not len(n): continue
        if match:
            for a in p.itertuples():
                nn = n[(n.kp - a.kp).abs() <= 2][col].values
                if len(nn): num += auc([getattr(a, col)], nn) * len(nn); den += len(nn)
        else: num += auc(p[col], n[col]) * len(p) * len(n); den += len(p) * len(n)
    return (num / den if den else np.nan), int(den)
def boot(g, col, ycol, match=False, B=300):
    g = g.assign(eid=g.task + "#" + g.init.astype(str) + "#" + g.r.astype(str)); grp = g.groupby(["task", ycol]).eid.apply(list); idx = {e: h for e, h in g.groupby("eid")}
    bs = [pair(pd.concat([idx[e] for ids in grp for e in rng.choice(ids, len(ids))]), col, ycol, match)[0] for _ in range(B)]
    return np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
SC = [("Ours (pre)", "Ours_pre"), ("Ours (post)", "Ours_post"), ("호출 번호 (pre)", "clock_pre"), ("latent 헤드 pre", "H_pre_{y}"), ("latent 헤드 post", "H_post_{y}"), ("latent 헤드 post-pre", "H_diff_{y}")]
for yc, title in (("y65", "양성 = 정정 정의 잘못 놓음 65"), ("ycmd", "민감도: 양성 = 그리퍼 열림 명령 기준 wrong 전체")):
    G = D[D[yc].isin([0, 1])]
    tasks_both = [t for t, h in G.groupby("task") if (h[yc] == 1).sum() and (h[yc] == 0).sum()]
    print(f"\n===== {title} : 양성과 정상이 둘 다 있는 과제 {len(tasks_both)}개, 그 안의 양성 {int(G[G.task.isin(tasks_both)][yc].sum())} / 정상 {int((G[G.task.isin(tasks_both)][yc]==0).sum())} =====")
    rows = []
    for nm, c in SC:
        c = c.format(y=yc); a, n = pair(G, c, yc); lo, hi = boot(G, c, yc); am, nm_ = pair(G, c, yc, True); lo2, hi2 = boot(G, c, yc, True)
        aps, prev = [], []
        for t in tasks_both:
            h = G[G.task == t].dropna(subset=[c])
            if (h[yc] == 1).sum() and (h[yc] == 0).sum(): aps.append(ap(h[c].values, h[yc].values.astype(int))); prev.append(h[yc].mean())
        rows.append(dict(점수=nm, 과제안_AUROC=f"{a:.3f} [{lo:.2f},{hi:.2f}]", 쌍=n, 호출맞춤_AUROC=f"{am:.3f} [{lo2:.2f},{hi2:.2f}]", 맞춤쌍=nm_, AUPRC_과제평균=f"{np.mean(aps):.3f}", 기준_양성비율=f"{np.mean(prev):.3f}"))
    T = pd.DataFrame(rows); print(T.to_string(index=False)); T.to_csv(OUT / f"place_overall_{yc}.csv", index=False)
    rows = []
    for t in tasks_both:
        h = G[G.task == t]; npos, nneg = int((h[yc] == 1).sum()), int((h[yc] == 0).sum()); row = dict(task=t.replace("libero_", ""), 잘못놓음=npos, 정상=nneg, post있는_잘못=int(h[(h[yc]==1)].Ours_post.notna().sum()), post있는_정상=int(h[(h[yc]==0)].Ours_post.notna().sum()))
        for nm, c in (("Ours pre", "Ours_pre"), ("Ours post", "Ours_post"), ("헤드 pre", f"H_pre_{yc}"), ("헤드 post", f"H_post_{yc}"), ("호출 번호", "clock_pre")):
            hh = h.dropna(subset=[c]); p_, n_ = hh[hh[yc] == 1][c].values, hh[hh[yc] == 0][c].values
            if len(p_) >= 3 and len(n_) >= 3:
                b = [auc(rng.choice(p_, len(p_)), rng.choice(n_, len(n_))) for _ in range(300)]
                row[nm] = f"{auc(p_, n_):.2f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}] AP {ap(hh[c].values, hh[yc].values.astype(int)):.2f}"
            else: row[nm] = f"— ({len(p_)}/{len(n_)})"
        rows.append(row)
    T = pd.DataFrame(rows); print(T.to_string(index=False)); T.to_csv(OUT / f"place_pertask_{yc}.csv", index=False)
