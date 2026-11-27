"""v2 첫 파지 성공 분류기 (LOTO 18 fold x 시드 3) + guidance 용 fold 모델 저장. 출력 results_tc_cls/.
입력: P6 = prefix agg6144 (학습 fold 상태로만 표준화·PCA 128) + T = 후보 청크 앞 EXEC 스텝(환경 단위, 학습 fold 로 표준화).
손실: BCE(클래스 가중 on/off) + λ·상태 내 (성공,실패) 쌍 logistic (λ∈{0,1}). 하이퍼파라미터(가중·λ·epoch)는 학습 과제 3개 내부 검증
(혼합 상태 쌍 정확도, 동률 시 log-loss)으로만 선택. 평가: 혼합 상태 구분, 선택 성공률, 무작위 선택 귀무분포(시뮬레이션), 상태 부트스트랩 CI.
타깃은 헤드와 무관(실제 첫 파지 결과) -> 헤드 누수 없음."""
import argparse, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
HERE = Path(__file__).resolve().parent; dev = "cuda"; NPC = 128; EPOCHS = 300; EV = 20

class Net(nn.Module):
    def __init__(self, d): super().__init__(); self.f = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
    def forward(self, x): return self.f(x)[:, 0]

def load(EX):
    V2 = {json.loads(l)["order"]: json.loads(l) for l in (HERE / f"results_tc_v2/full_e{EX}/states.jsonl").read_text().splitlines() if l.strip()}
    ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
    rows, T, P = [], [], []
    for o in sorted(V2):
        r = V2[o]; ch = np.load(HERE / ("results_tc_r3/full" if o in v20 else "results_tc_r4/full") / f"o{o:03d}.npz")["cand_chunk"]; p = np.load(HERE / f"results_tc_prefix/full/o{o:03d}.npz")["agg6144"]
        for s in range(8):
            rows.append(dict(order=o, task=r["task"], cand=s, trigger=r["trigger"], y=int(r["result"][s].startswith("정상파지")))); T.append(ch[s, :EX].reshape(-1)); P.append(p)
    return pd.DataFrame(rows), np.array(T, np.float32), np.array(P, np.float32)

def prep(P, T, sidx, fit):
    u = np.unique(sidx[fit]); rows = np.array([np.nonzero(sidx == o)[0][0] for o in u]); Xs = P[rows]
    pm, ps = Xs.mean(0), Xs.std(0) + 1e-6; _, _, Vt = np.linalg.svd((Xs - pm) / ps, full_matrices=False); V = Vt[:min(NPC, len(u) - 1)]
    Zp = ((P - pm) / ps) @ V.T; tm, ts = T[fit].mean(0), T[fit].std(0) + 1e-6; Zt = (T - tm) / ts
    X = np.concatenate([Zp, Zt], 1).astype(np.float32); xm, xs = X[fit].mean(0), X[fit].std(0) + 1e-6
    return (X - xm) / xs, dict(pm=pm, ps=ps, V=V, tm=tm, ts=ts, xm=xm, xs=xs)

def pairs(sidx, y):
    I, J = [], []
    for o in np.unique(sidx):
        ix = np.nonzero(sidx == o)[0]
        for i in ix[y[ix] == 1]:
            for j in ix[y[ix] == 0]: I.append(i); J.append(j)
    return np.array(I, int), np.array(J, int)

def fit(X, y, sidx, tr, cw, lam, seed, va=None, epochs=EPOCHS):
    torch.manual_seed(seed); Xt = torch.tensor(X, device=dev); Y = torch.tensor(y, dtype=torch.float32, device=dev); itr = torch.tensor(np.nonzero(tr)[0], device=dev)
    pw = torch.tensor((1 - y[tr].mean()) / max(y[tr].mean(), 1e-3) if cw else 1.0, device=dev)
    I, J = pairs(sidx[tr], y[tr]); trix = np.nonzero(tr)[0]; I, J = torch.tensor(trix[I], device=dev), torch.tensor(trix[J], device=dev)
    net = Net(X.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); hist = []
    for ep in range(1, epochs + 1):
        net.train(); z = net(Xt); loss = nn.functional.binary_cross_entropy_with_logits(z[itr], Y[itr], pos_weight=pw)
        if lam > 0 and len(I): loss = loss + lam * nn.functional.softplus(-(z[I] - z[J])).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if va is not None and ep % EV == 0:
            net.eval()
            with torch.no_grad(): zv = net(Xt).cpu().numpy()
            hist.append((ep, pair_acc(zv, y, sidx, va), logloss(zv, y, va)))
    net.eval()
    with torch.no_grad(): return net(Xt).cpu().numpy(), hist, net

def pair_acc(z, y, sidx, m):
    a = []
    for o in np.unique(sidx[m]):
        ix = np.nonzero((sidx == o) & m)[0]; s, f = z[ix][y[ix] == 1], z[ix][y[ix] == 0]
        if len(s) and len(f): a.append(np.mean((s[:, None] > f[None]) + .5 * (s[:, None] == f[None])))
    return float(np.mean(a)) if a else np.nan
def logloss(z, y, m): p = 1 / (1 + np.exp(-z[m])); return float(-np.mean(y[m] * np.log(p + 1e-7) + (1 - y[m]) * np.log(1 - p + 1e-7)))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exec", type=int, default=25); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args()
    D, T, P = load(args.exec); sidx = D.order.values; y = D.y.values; tasks = sorted(D.task.unique()); OUT = HERE / f"results_tc_cls/e{args.exec}{'_smoke' if args.smoke else ''}"; OUT.mkdir(parents=True, exist_ok=True)
    rows, sel = [], []; t0 = time.time(); folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]
    for Tk in folds:
        te = (D.task == Tk).values; tr = ~te; trt = [t for t in tasks if t != Tk]
        for seed in seeds:
            rng = np.random.default_rng(1000 * seed + tasks.index(Tk)); inner = set(rng.choice(trt, 3, replace=False)); va = tr & D.task.isin(inner).values; itr = tr & ~va
            Xi, _ = prep(P, T, sidx, itr); best = []
            for cw in (False, True):
                for lam in (0.0, 1.0):
                    _, hist, _ = fit(Xi, y, sidx, itr, cw, lam, seed, va)
                    ep, acc, ll = max(hist, key=lambda h: (np.nan_to_num(h[1], nan=-1), -h[2])); best.append((cw, lam, ep, acc, ll))
            cw, lam, ep, _, _ = max(best, key=lambda b: (np.nan_to_num(b[3], nan=-1), -b[4]))
            sel.append(dict(fold=Tk, seed=seed, cw=cw, lam=lam, epoch=ep, inner=[list(map(lambda v: v if not isinstance(v, (np.floating,)) else float(v), b)) for b in best]))
            X, prm = prep(P, T, sidx, tr); z, _, net = fit(X, y, sidx, tr, cw, lam, seed, epochs=ep)
            for i in np.nonzero(te)[0]: rows.append(dict(fold=Tk, seed=seed, order=int(sidx[i]), cand=int(D.cand[i]), z=float(z[i]), y=int(y[i]), trigger=bool(D.trigger[i])))
            if seed == 0:
                torch.save(dict(state=net.state_dict(), d=X.shape[1], prm={k: torch.tensor(v) for k, v in prm.items()}, exec=args.exec, cw=cw, lam=lam, epoch=ep), OUT / f"model_{Tk.replace('/', '_')}.pt")
        print(f"[{Tk}] ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False); json.dump(sel, open(OUT / "selection.json", "w"), ensure_ascii=False, indent=1)
    P_ = pd.DataFrame(rows); avg = P_.groupby(["order", "cand"], as_index=False).agg(z=("z", "mean"), y=("y", "first"), trigger=("trigger", "first"))
    Z = avg.sort_values(["order", "cand"]).z.values.reshape(-1, 8); Y = avg.sort_values(["order", "cand"]).y.values.reshape(-1, 8); TR = avg.groupby("order").trigger.first().values
    mix = (Y.sum(1) > 0) & (Y.sum(1) < 8); pick = Y[np.arange(len(Y)), Z.argmax(1)]; rnd = Y.mean(1); rng = np.random.default_rng(0)
    null = np.array([Y[np.arange(len(Y)), rng.integers(0, 8, len(Y))].mean() for _ in range(20000)])
    b = rng.choice(len(Y), (5000, len(Y))); d = pick - rnd; ci = np.percentile(d[b].mean(1), [2.5, 97.5])
    ga = []
    for k in np.nonzero(mix)[0]: s, f = Z[k][Y[k] == 1], Z[k][Y[k] == 0]; ga.append(np.mean((s[:, None] > f[None]) + .5 * (s[:, None] == f[None])))
    print(f"\n상태 {len(Y)} (혼합 {mix.sum()}) | 혼합 상태 구분 {np.mean(ga):.3f} | 선택 성공률 {pick.mean():.3f} vs 무작위 기대 {rnd.mean():.3f}, 후보0 {Y[:, 0].mean():.3f}, Oracle {Y.max(1).mean():.3f}")
    print(f"  무작위 대비 차 {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] | 무작위 선택 귀무분포 p(≥관측) = {(np.sum(null >= pick.mean()) + 1) / (len(null) + 1):.4f}")
    print(f"  트리거: 선택 {pick[TR].mean():.3f} vs 무작위 {rnd[TR].mean():.3f}, 후보0 {Y[TR, 0].mean():.3f}, Oracle {Y[TR].max(1).mean():.3f} | 혼합: 선택 {pick[mix].mean():.3f} vs 무작위 {rnd[mix].mean():.3f}")

if __name__ == "__main__":
    main()
