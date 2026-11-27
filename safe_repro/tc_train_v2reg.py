"""교수님 설계: 현재 VLA latent + 후보 trajectory -> 미래 Failure Score(기존 Ours/Head T) 회귀. 데이터 v2(후보 25스텝 실행). 출력 results_tc_v2reg/.
타깃(fold T 마다 H_{-T} 로 재계산, 저장 latent 사용):
  'first' = 후보 실행(EXEC 스텝) 직후 첫 정책 호출 시점 점수 (주 타깃)  /  'mean' = 롤아웃 전체 호출 평균 (보조)
  호출이 없는 후보(후보 실행 중 과제 성공)는 학습에서 제외, 평가 예측은 포함.
입력: P6(prefix agg6144, fold 내부 표준화+PCA128) | Lstate(cand_latent[0]) | Lcand(cand_latent[s]) + T(후보 청크 앞 EXEC 스텝).
손실: MSE + λ·상태 내 RankNet(타깃 순서, |Δ|<0.01 제외), λ∈{0,0.1,1}·epoch 는 학습 과제 3개 내부 검증(상태 내 순위 정확도, 동률 MSE).
평가: MAE, 상태 내 순위, 혼합 상태 첫 파지 구분, Best-of-8 선택 성공률 vs 무작위(귀무분포 시뮬레이션)·Ours·후보0·Oracle. fold 모델(seed 0) 저장(guidance 용)."""
import argparse, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
HERE = Path(__file__).resolve().parent; dev = "cuda"; NPC = 128; EPOCHS = 300; EV = 20; TAU = 0.01; LAMS = (0.0, 0.1, 1.0)
class Net(nn.Module):
    def __init__(self, d): super().__init__(); self.f = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
    def forward(self, x): return self.f(x)[:, 0]
def hs(h, x): return ((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + np.float32(h["b"])

def load(EX):
    V2 = {json.loads(l)["order"]: json.loads(l) for l in (HERE / f"results_tc_v2/full_e{EX}/states.jsonl").read_text().splitlines() if l.strip()}
    ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
    rows, T, P, LS, LC, LAT = [], [], [], [], [], []
    for o in sorted(V2):
        r = V2[o]; old = np.load(HERE / ("results_tc_r3/full" if o in v20 else "results_tc_r4/full") / f"o{o:03d}.npz"); p = np.load(HERE / f"results_tc_prefix/full/o{o:03d}.npz")["agg6144"]
        z = np.load(HERE / f"results_tc_v2/full_e{EX}/o{o:03d}.npz")
        for s in range(8):
            rows.append(dict(order=o, task=r["task"], cand=s, trigger=r["trigger"], y=int(r["result"][s].startswith("정상파지")), n_calls=len(r["call_t"][s])))
            T.append(old["cand_chunk"][s, :EX].reshape(-1)); P.append(p); LS.append(old["cand_latent"][0]); LC.append(old["cand_latent"][s]); LAT.append(z[f"c{s}_lat"])
    return pd.DataFrame(rows), dict(T=np.array(T, np.float32), P6=np.array(P, np.float32), Lstate=np.array(LS, np.float32), Lcand=np.array(LC, np.float32)), LAT

def prep(F, names, sidx, fit):
    parts, prm = [], {}
    for n in names:
        X = F[n]
        if n == "P6":
            u = np.unique(sidx[fit]); rows = np.array([np.nonzero(sidx == o)[0][0] for o in u]); pm, ps = X[rows].mean(0), X[rows].std(0) + 1e-6
            _, _, Vt = np.linalg.svd((X[rows] - pm) / ps, full_matrices=False); V = Vt[:min(NPC, len(u) - 1)]; parts.append(((X - pm) / ps) @ V.T); prm.update(pm=pm, ps=ps, V=V)
        else: parts.append(X)
    X = np.concatenate(parts, 1).astype(np.float32); xm, xs = X[fit].mean(0), X[fit].std(0) + 1e-6; prm.update(xm=xm, xs=xs); return (X - xm) / xs, prm

def pairs_of(sidx, y, m):
    I, J, W = [], [], []
    for o in np.unique(sidx[m]):
        ix = np.nonzero((sidx == o) & m)[0]
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                i, j = ix[a], ix[b]; d = y[i] - y[j]
                if abs(d) < TAU: continue
                if d < 0: i, j = j, i
                I.append(i); J.append(j); W.append(min(abs(d) / 0.05, 1.0))
    return np.array(I, int), np.array(J, int), np.array(W, np.float32)
def rank_acc(p, y, sidx, m):
    a = []
    for o in np.unique(sidx[m]):
        ix = np.nonzero((sidx == o) & m)[0]; v = []
        for x in range(len(ix)):
            for z in range(x + 1, len(ix)):
                d = y[ix[x]] - y[ix[z]]
                if abs(d) >= TAU: e = p[ix[x]] - p[ix[z]]; v.append(.5 if e == 0 else float(np.sign(e) == np.sign(d)))
        if v: a.append(np.mean(v))
    return float(np.mean(a)) if a else np.nan

def fit(X, y, sidx, tr, lam, seed, va=None, epochs=EPOCHS):
    torch.manual_seed(seed); ok = tr & np.isfinite(y); ym, ys = y[ok].mean(), y[ok].std() + 1e-6; Xt = torch.tensor(X, device=dev)
    Y = torch.tensor(np.nan_to_num((y - ym) / ys), dtype=torch.float32, device=dev); itr = torch.tensor(np.nonzero(ok)[0], device=dev)
    I, J, W = (torch.tensor(a, device=dev) for a in pairs_of(sidx, y, ok)); net = Net(X.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); hist = []
    for ep in range(1, epochs + 1):
        net.train(); p = net(Xt); loss = ((p[itr] - Y[itr]) ** 2).mean()
        if lam > 0 and len(I): loss = loss + lam * (W * nn.functional.softplus(-(p[I] - p[J]))).sum() / W.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if va is not None and ep % EV == 0:
            net.eval()
            with torch.no_grad(): pv = net(Xt).cpu().numpy() * ys + ym
            m = va & np.isfinite(y); hist.append((ep, rank_acc(pv, y, sidx, m), float(np.mean((pv[m] - y[m]) ** 2))))
    net.eval()
    with torch.no_grad(): return net(Xt).cpu().numpy() * ys + ym, hist, net, (ym, ys)

CFG = {"P6+T": ("P6", "T"), "Lstate+T": ("Lstate", "T"), "Lcand+T": ("Lcand", "T")}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exec", type=int, default=25); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--targets", default="first,mean"); args = ap.parse_args()
    D, F, LAT = load(args.exec); sidx = D.order.values; tasks = sorted(D.task.unique()); H = np.load(HERE / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    OUT = HERE / f"results_tc_v2reg/e{args.exec}{'_smoke' if args.smoke else ''}"; OUT.mkdir(parents=True, exist_ok=True)
    folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]; rows, sel = [], []; t0 = time.time()
    for Tk in folds:
        h = H[Tk]; te = (D.task == Tk).values; tr = ~te; trt = [t for t in tasks if t != Tk]
        tgt = {"first": np.array([hs(h, L[0]) if len(L) else np.nan for L in LAT]), "mean": np.array([hs(h, L).mean() if len(L) else np.nan for L in LAT])}
        ours_now = hs(h, F["Lcand"])
        for tn in args.targets.split(","):
            y = tgt[tn]
            for cfg, names in CFG.items():
                for seed in seeds:
                    rng = np.random.default_rng(1000 * seed + tasks.index(Tk)); inner = set(rng.choice(trt, 3, replace=False)); va = tr & D.task.isin(inner).values; itr = tr & ~va
                    Xi, _ = prep(F, names, sidx, itr); best = []
                    for lam in LAMS:
                        _, hist, _, _ = fit(Xi, y, sidx, itr, lam, seed, va); ep, acc, mse = max(hist, key=lambda r: (np.nan_to_num(r[1], nan=-1), -r[2])); best.append((lam, ep, acc, mse))
                    lam, ep, _, _ = max(best, key=lambda b: (np.nan_to_num(b[2], nan=-1), -b[3]))
                    sel.append(dict(fold=Tk, target=tn, config=cfg, seed=seed, lam=lam, epoch=ep, inner=[[float(v) for v in b] for b in best]))
                    X, prm = prep(F, names, sidx, tr); p, _, net, (ym, ys) = fit(X, y, sidx, tr, lam, seed, epochs=ep)
                    for i in np.nonzero(te)[0]:
                        rows.append(dict(fold=Tk, target=tn, config=cfg, seed=seed, order=int(sidx[i]), cand=int(D.cand[i]), pred=float(p[i]), y_score=float(y[i]), ours_now=float(ours_now[i]), y=int(D.y[i]), trigger=bool(D.trigger[i])))
                    if seed == 0:
                        torch.save(dict(state=net.state_dict(), d=X.shape[1], names=names, prm={k: torch.tensor(np.asarray(v)) for k, v in prm.items()}, ym=float(ym), ys=float(ys), exec=args.exec, lam=lam, epoch=ep),
                                   OUT / f"model_{tn}_{cfg}_{Tk.replace('/', '_')}.pt")
        print(f"[{Tk}] ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False); json.dump(sel, open(OUT / "selection.json", "w"), ensure_ascii=False, indent=1); evaluate(OUT)

def evaluate(OUT):
    P = pd.read_csv(OUT / "predictions.csv"); rng = np.random.default_rng(0)
    for (tn, cfg), g in P.groupby(["target", "config"], sort=False):
        a = g.groupby(["order", "cand"], as_index=False).agg(pred=("pred", "mean"), ys=("y_score", "first"), on=("ours_now", "first"), y=("y", "first"), tr=("trigger", "first")).sort_values(["order", "cand"])
        n = a.order.nunique(); Pm, Ys, Y, ON = (a[c].values.reshape(n, 8) for c in ("pred", "ys", "y", "on")); TR = a.tr.values.reshape(n, 8)[:, 0].astype(bool)
        mix = (Y.sum(1) > 0) & (Y.sum(1) < 8); pick = Y[np.arange(n), Pm.argmin(1)]; rnd = Y.mean(1)
        null = np.array([Y[np.arange(n), rng.integers(0, 8, n)].mean() for _ in range(20000)]); d = pick - rnd; ci = np.percentile(d[rng.choice(n, (5000, n))].mean(1), [2.5, 97.5])
        ra = []
        for k in range(n):
            v = []
            for i in range(8):
                for j in range(i + 1, 8):
                    if np.isfinite(Ys[k, i]) and np.isfinite(Ys[k, j]) and abs(Ys[k, i] - Ys[k, j]) >= TAU: e = Pm[k, i] - Pm[k, j]; v.append(.5 if e == 0 else float(np.sign(e) == np.sign(Ys[k, i] - Ys[k, j])))
            if v: ra.append(np.mean(v))
        ga = [np.mean((Pm[k][Y[k] == 1][:, None] < Pm[k][Y[k] == 0][None]) + .5 * (Pm[k][Y[k] == 1][:, None] == Pm[k][Y[k] == 0][None])) for k in np.nonzero(mix)[0]]
        tgt_pick = Y[np.arange(n), np.where(np.isfinite(Ys), Ys, -1e9).argmin(1)]; on_pick = Y[np.arange(n), ON.argmin(1)]; ok = np.isfinite(Ys)
        print(f"[{tn} | {cfg}] MAE {np.abs(Pm - Ys)[ok].mean():.3f} | 상태안 순위 {np.mean(ra):.3f} | 혼합({mix.sum()}) 첫파지 구분 {np.mean(ga):.3f} | 선택 {pick.mean():.3f} vs 무작위 {rnd.mean():.3f} "
              f"차 {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={(np.sum(null >= pick.mean()) + 1) / 20001:.4f} | 트리거 {pick[TR].mean():.3f} vs {rnd[TR].mean():.3f} | 혼합 {pick[mix].mean():.3f} vs {rnd[mix].mean():.3f} "
              f"| 참고: 후보0 {Y[:, 0].mean():.3f}, Ours(현재) {on_pick.mean():.3f}, 실제 미래점수 선택 {tgt_pick.mean():.3f}, Oracle {Y.max(1).mean():.3f}")

if __name__ == "__main__":
    main()
