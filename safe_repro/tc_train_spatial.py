"""(a) 공간 정보를 유지한 VLA latent: prefix 이미지 토큰 8x8 격자 x 카메라 2(정면·손목) + 언어 토큰 평균, + 후보 trajectory -> Head T 미래 Failure Score.
데이터: tc_train_mix 와 동일(혼합 후보, 스크립트 포함). 타깃 first(후보 실행 후 첫 호출), fold T 마다 H_{-T} 재계산.
토큰 PCA(2048->16, 이미지·언어 각각)는 학습 fold 상태로만 적합. 모델: 1x1 conv(16->32)->3x3 conv(32->8)->spatial softmax 키포인트(카메라당 8개 x,y) + 이미지 평균 특징 + 언어 PCA
+ 표준화 trajectory(350) -> MLP(128,128). 손실 MSE + λ·상태 내 RankNet, λ∈{0,0.1,1}·epoch 내부 검증(학습 과제 3개). LOTO 18 x 시드 3. fold 모델(seed 0) 저장."""
import argparse, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
import tc_train_mix as MX, tc_train_v2reg as RG
HERE = Path(__file__).resolve().parent; dev = "cuda"; K = 16; EPOCHS = 300; EV = 20

class SpatialNet(nn.Module):
    def __init__(self, k=K, nkp=8, dt=350):
        super().__init__(); self.c1 = nn.Conv2d(k, 32, 1); self.c2 = nn.Conv2d(32, nkp, 3, padding=1); self.nkp = nkp
        g = torch.linspace(-1, 1, 8); yy, xx = torch.meshgrid(g, g, indexing="ij"); self.register_buffer("xx", xx.reshape(-1)); self.register_buffer("yy", yy.reshape(-1))
        self.mlp = nn.Sequential(nn.Linear(2 * nkp * 2 + 2 * k + k + dt, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
    def forward(self, img, lang, traj):  # img (N,2,k,8,8) lang (N,k) traj (N,dt) -- 모두 표준화됨
        N = img.shape[0]; f = []
        for c in range(2):
            h = torch.relu(self.c1(img[:, c])); s = torch.softmax(self.c2(h).reshape(N, self.nkp, -1), -1)
            f += [(s * self.xx).sum(-1), (s * self.yy).sum(-1)]
        f += [img.mean((3, 4)).reshape(N, -1), lang, traj]; return self.mlp(torch.cat(f, 1))[:, 0]

def token_pca(PI, PL, rows):
    """PI (S,128,2048) PL list of (n,2048); rows = 학습 상태 인덱스 -> 변환 함수와 파라미터"""
    Xi = PI[rows].reshape(-1, PI.shape[-1]); mi, si = Xi.mean(0), Xi.std(0) + 1e-6; _, _, Vi = np.linalg.svd((Xi - mi) / si, full_matrices=False); Vi = Vi[:K]
    Ln = np.stack([PL[r].mean(0) for r in rows]); ml, sl = Ln.mean(0), Ln.std(0) + 1e-6; _, _, Vl = np.linalg.svd((Ln - ml) / sl, full_matrices=False); Vl = Vl[:K]
    return dict(mi=mi, si=si, Vi=Vi, ml=ml, sl=sl, Vl=Vl)
def apply_pca(pi, pl_mean, p):
    z = ((pi - p["mi"]) / p["si"]) @ p["Vi"].T  # (...,128,K)
    z = z.reshape(*z.shape[:-2], 2, 8, 8, K); z = np.moveaxis(z, -1, -3)  # (...,2,K,8,8)
    return z.astype(np.float32), (((pl_mean - p["ml"]) / p["sl"]) @ p["Vl"].T).astype(np.float32)

def fit(IMG, LANG, TR, y, sidx, tr, lam, seed, va=None, epochs=EPOCHS):
    torch.manual_seed(seed); ok = tr & np.isfinite(y); ym, ys = y[ok].mean(), y[ok].std() + 1e-6
    im_m, im_s = IMG[tr].mean((0, 3, 4), keepdims=True), IMG[tr].std((0, 3, 4), keepdims=True) + 1e-6; la_m, la_s = LANG[tr].mean(0), LANG[tr].std(0) + 1e-6; tm, ts = TR[tr].mean(0), TR[tr].std(0) + 1e-6
    I_ = torch.tensor((IMG - im_m) / im_s, device=dev); L_ = torch.tensor((LANG - la_m) / la_s, device=dev); T_ = torch.tensor((TR - tm) / ts, device=dev)
    Y = torch.tensor(np.nan_to_num((y - ym) / ys), dtype=torch.float32, device=dev); itr = torch.tensor(np.nonzero(ok)[0], device=dev)
    Ii, Ji, Wi = (torch.tensor(a, device=dev) for a in RG.pairs_of(sidx, y, ok)); net = SpatialNet(dt=TR.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); hist = []
    for ep in range(1, epochs + 1):
        net.train(); p = net(I_, L_, T_); loss = ((p[itr] - Y[itr]) ** 2).mean()
        if lam > 0 and len(Ii): loss = loss + lam * (Wi * nn.functional.softplus(-(p[Ii] - p[Ji]))).sum() / Wi.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if va is not None and ep % EV == 0:
            net.eval()
            with torch.no_grad(): pv = net(I_, L_, T_).cpu().numpy() * ys + ym
            m = va & np.isfinite(y); hist.append((ep, RG.rank_acc(pv, y, sidx, m), float(np.mean((pv[m] - y[m]) ** 2))))
    net.eval()
    with torch.no_grad(): out = net(I_, L_, T_).cpu().numpy() * ys + ym
    return out, hist, net, dict(im_m=im_m, im_s=im_s, la_m=la_m, la_s=la_s, tm=tm, ts=ts, ym=ym, ys=ys)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args()
    D, F, LAT = MX.load(); sidx = D.order.values; tasks = sorted(D.task.unique()); H = np.load(HERE / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    us = np.unique(sidx); PX = {o: np.load(HERE / f"results_tc_prefix/full/o{o:03d}.npz") for o in us}; PI = np.stack([PX[o]["pre_img"] for o in us]); PL = [PX[o]["pre_lang"] for o in us]; spos = {o: i for i, o in enumerate(us)}
    srow = np.array([spos[o] for o in sidx]); TR = F["T"]
    OUT = HERE / f"results_tc_spatial{'_smoke' if args.smoke else ''}"; OUT.mkdir(exist_ok=True); rows, sel = [], []; t0 = time.time()
    folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]
    for Tk in folds:
        h = H[Tk]; te = (D.task == Tk).values; tr = ~te; trt = [t for t in tasks if t != Tk]
        y = np.array([RG.hs(h, L[0]) if len(L) else np.nan for L in LAT])
        for seed in seeds:
            rng = np.random.default_rng(1000 * seed + tasks.index(Tk)); inner = set(rng.choice(trt, 3, replace=False)); va = tr & D.task.isin(inner).values; itr = tr & ~va
            p_in = token_pca(PI, PL, np.unique(srow[itr])); zi, zl = apply_pca(PI, np.stack([x.mean(0) for x in PL]), p_in); best = []
            for lam in RG.LAMS:
                _, hist, _, _ = fit(zi[srow], zl[srow], TR, y, sidx, itr, lam, seed, va); ep, acc, mse = max(hist, key=lambda r: (np.nan_to_num(r[1], nan=-1), -r[2])); best.append((lam, ep, acc, mse))
            lam, ep, _, _ = max(best, key=lambda b: (np.nan_to_num(b[2], nan=-1), -b[3])); sel.append(dict(fold=Tk, seed=seed, lam=lam, epoch=ep))
            p_all = token_pca(PI, PL, np.unique(srow[tr])); zi, zl = apply_pca(PI, np.stack([x.mean(0) for x in PL]), p_all)
            pred, _, net, nrm = fit(zi[srow], zl[srow], TR, y, sidx, tr, lam, seed, epochs=ep)
            for i in np.nonzero(te)[0]: rows.append(dict(fold=Tk, target="first", var="spatial", seed=seed, order=int(sidx[i]), cand=D.cand[i], kind=D.kind[i], pred=float(pred[i]), y_score=float(y[i]), y=int(D.y[i]), trigger=bool(D.trigger[i])))
            if seed == 0: torch.save(dict(state=net.state_dict(), dt=TR.shape[1], pca={k: torch.tensor(v) for k, v in p_all.items()}, nrm={k: torch.tensor(np.asarray(v)) for k, v in nrm.items()}), OUT / f"model_{Tk.replace('/', '_')}.pt")
        print(f"[{Tk}] ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False); json.dump(sel, open(OUT / "selection.json", "w"), indent=1); MX.evaluate(OUT)

if __name__ == "__main__":
    main()
