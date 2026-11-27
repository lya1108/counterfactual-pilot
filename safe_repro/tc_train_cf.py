"""보간·섭동 데이터(results_cf_full)로 교수님 설계 Predictor 학습: 상태 latent(Prefix P6, PCA128 fold 내부) + 실행 trajectory(앞 50스텝) -> Head T 미래 점수.
타깃(fold T 마다 H_{-T} 로 저장 latent 에서 재계산): imm = 혼합 구간 직후 첫 정책 호출 점수(주), mean = 모든 호출 평균(비교).
손실: MSE (λ=0) vs MSE + 상태 내 RankNet (λ∈{0.1,1} 내부 검증 선택). 학습 데이터: interp_only(원본+주 경로 보간) vs all(모든 묶음).
평가(LOTO 18 x 시드 3, 평가 과제 미사용): 묶음별 MAE·상관, 상태 내 순위(타깃·첫 파지), π0.5 원본 주변 변화 예측(Δpred vs Δtrue: 섭동·그리퍼 시점),
  유한차분 방향 미분(ε=0.01) 부호 vs 실제 섭동 효과 부호, 원본 주변 후보 중 최저 예측 선택 성공률 vs 무작위."""
import json, time, argparse
import numpy as np, pandas as pd, torch
from pathlib import Path
from scipy.stats import spearmanr
import tc_train_v2reg as RG, tc_collect as TC
HERE = Path(__file__).resolve().parent; D_ = HERE / "results_cf_full/full"; dev = "cuda"

def load():
    R = pd.DataFrame([json.loads(l) for l in (D_ / "results.jsonl").read_text().splitlines()]); rows, T, P, LAT, PR = [], [], [], [], []
    for _, r in R.iterrows():
        z = np.load(D_ / f"o{r.order:03d}_{r.alpha}.npz"); seq = z["seq"]; seq = seq[:50] if len(seq) >= 50 else np.concatenate([seq, np.repeat(seq[-1:], 50 - len(seq), 0)])
        rows.append(dict(order=r.order, task=r.task, trigger=r.trigger, key=r.alpha, family=r.family, y=int(r.grasp))); T.append(seq.reshape(-1)); LAT.append(z["lat"]); PR.append(z["probe"].astype(bool))
        P.append(np.load(HERE / f"results_tc_prefix/full/o{r.order:03d}.npz")["agg6144"])
    return pd.DataFrame(rows), dict(P6=np.array(P, np.float32), T=np.array(T, np.float32)), LAT, PR

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args()
    D, F, LAT, PR = load(); sidx = D.order.values; tasks = sorted(D.task.unique()); H = np.load(HERE / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    OUT = HERE / f"results_cf_train{'_smoke' if args.smoke else ''}"; OUT.mkdir(exist_ok=True); rows, sel = [], []; t0 = time.time()
    print(f"롤아웃 {len(D)}, 상태 {D.order.nunique()}, 과제 {len(tasks)} | 묶음별 성공률 {D.groupby('family').y.mean().round(3).to_dict()}", flush=True)
    folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]
    for Tk in folds:
        h = H[Tk]; te = (D.task == Tk).values
        tg = {"imm": np.array([RG.hs(h, L[~p][0]) if (~p).any() else np.nan for L, p in zip(LAT, PR)]), "mean": np.array([RG.hs(h, L).mean() if len(L) else np.nan for L in LAT])}
        trt = [t for t in tasks if t != Tk]
        for tn, y in tg.items():
            for data in ("interp_only", "all"):
                use = D.family.isin(["orig", "interp"]).values if data == "interp_only" else np.ones(len(D), bool); tr = ~te & use
                for loss in ("mse", "mse+rank"):
                    for seed in seeds:
                        rng = np.random.default_rng(1000 * seed + tasks.index(Tk)); inner = set(rng.choice(trt, min(3, len(trt) - 1), replace=False)); va = tr & D.task.isin(inner).values; itr = tr & ~va
                        Xi, _ = RG.prep(F, ("P6", "T"), sidx, itr); best = []
                        for lam in ((0.0,) if loss == "mse" else (0.1, 1.0)):
                            _, hist, _, _ = RG.fit(Xi, y, sidx, itr, lam, seed, va); ep, acc, mse = (min(hist, key=lambda r: r[2]) if loss == "mse" else max(hist, key=lambda r: (np.nan_to_num(r[1], nan=-1), -r[2]))); best.append((lam, ep, acc, mse))
                        lam, ep, _, _ = max(best, key=lambda b: (np.nan_to_num(b[2], nan=-1), -b[3])); sel.append(dict(fold=Tk, target=tn, data=data, loss=loss, seed=seed, lam=lam, epoch=ep))
                        X, prm = RG.prep(F, ("P6", "T"), sidx, tr); p, _, net, (ym, ys) = RG.fit(X, y, sidx, tr, lam, seed, epochs=ep)
                        # 유한차분 방향 미분: 같은 상태 π0.5 원본 행동에서 각 섭동 방향으로 ε=0.01
                        xm, xs = prm["xm"], prm["xs"]; dd = {}
                        for i in np.nonzero(te & (D.family == "perturb").values)[0]:
                            o = sidx[i]; j = np.nonzero((sidx == o) & (D.key == "pi_orig").values)[0][0]; dvec = F["T"][i] - F["T"][j]; dvec = dvec / (np.linalg.norm(dvec) + 1e-9)
                            Xb = np.concatenate([X[j][None]] * 2); Xb[1, -350:] += 0.01 * dvec / xs[-350:]
                            with torch.no_grad(): v = net(torch.tensor(Xb, device=dev)).cpu().numpy() * ys
                            dd[i] = float(v[1] - v[0])
                        for i in np.nonzero(te)[0]:
                            rows.append(dict(fold=Tk, target=tn, data=data, loss=loss, seed=seed, order=int(sidx[i]), key=D.key[i], family=D.family[i], pred=float(p[i]), y_score=float(y[i]), y=int(D.y[i]), trigger=bool(D.trigger[i]), dirderiv=dd.get(i, np.nan)))
                        if seed == 0: torch.save(dict(state=net.state_dict(), d=X.shape[1], prm={k: torch.tensor(np.asarray(v)) for k, v in prm.items()}, ym=float(ym), ys=float(ys)), OUT / f"model_{tn}_{data}_{loss}_{Tk.replace('/', '_')}.pt")
        print(f"[{Tk}] ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False); json.dump(sel, open(OUT / "selection.json", "w"), indent=1); evaluate(OUT)

def evaluate(OUT):
    P = pd.read_csv(OUT / "predictions.csv"); rng = np.random.default_rng(0)
    def boot(v): v = np.asarray([x for x in v if np.isfinite(x)]); b = rng.choice(v, (3000, len(v))).mean(1) if len(v) else [np.nan]; return (v.mean() if len(v) else np.nan), np.percentile(b, 2.5), np.percentile(b, 97.5)
    for (tn, data, loss), g in P.groupby(["target", "data", "loss"], sort=False):
        a = g.groupby(["order", "key"], as_index=False).agg(pred=("pred", "mean"), ys=("y_score", "first"), y=("y", "first"), fam=("family", "first"), dd=("dirderiv", "mean"))
        out = [f"[{tn} | {data} | {loss}]"]
        for fam in ("interp", "alt_path", "perturb", "grip_shift"):
            x = a[a.fam == fam]; ok = np.isfinite(x.ys)
            if len(x): out.append(f"{fam}: MAE {np.abs(x.pred - x.ys)[ok].mean():.3f} r {np.corrcoef(x.pred[ok], x.ys[ok])[0, 1]:.2f}")
        ra, ga, dl, sg, dsg, sel_l, rnd_l = [], [], [], [], [], [], []
        for o, x in a.groupby("order"):
            v, pv, yy = x.ys.values, x.pred.values, x.y.values; m = np.isfinite(v); d = v[m][:, None] - v[m][None]; e = pv[m][:, None] - pv[m][None]; k = np.triu(np.abs(d) >= 0.01, 1)
            if k.any(): ra.append(np.mean(np.sign(e[k]) == np.sign(d[k])))
            if 0 < yy.sum() < len(yy): s_, f_ = pv[yy == 1], pv[yy == 0]; ga.append(np.mean((s_[:, None] < f_[None]) + .5 * (s_[:, None] == f_[None])))
            base = x[x.key == "pi_orig"]; loc = x[x.fam.isin(["perturb", "grip_shift"])]
            if len(base) and len(loc) and np.isfinite(base.ys.iloc[0]):
                dt, dp = loc.ys.values - base.ys.iloc[0], loc.pred.values - base.pred.iloc[0]; mm = np.isfinite(dt)
                if mm.sum() > 2: dl.append(spearmanr(dp[mm], dt[mm])[0])
                big = mm & (np.abs(dt) >= 0.05); sg += list(np.sign(dp[big]) == np.sign(dt[big]))
                pp = loc[loc.fam == "perturb"]; pm = np.isfinite(pp.dd) & np.isfinite(pp.ys) & (np.abs(pp.ys - base.ys.iloc[0]) >= 0.05)
                dsg += list(np.sign(pp.dd[pm]) == np.sign((pp.ys - base.ys.iloc[0])[pm]))
                cand = pd.concat([base, loc]); sel_l.append(cand.y.values[np.argmin(cand.pred.values)]); rnd_l.append(cand.y.mean())
        m1, l1, h1 = boot(ra); m2, l2, h2 = boot(ga); m3, l3, h3 = boot(dl); d_ = np.array(sel_l) - np.array(rnd_l); m4, l4, h4 = boot(d_)
        out.append(f"| 상태내 순위 {m1:.3f} [{l1:.2f}-{h1:.2f}] | 첫파지 구분 {m2:.3f} [{l2:.2f}-{h2:.2f}] (상태 {len(ga)}) | 원본 주변 Δ순위상관 {m3:+.3f} [{l3:+.2f},{h3:+.2f}] | Δ부호 {np.mean(sg):.3f} (n={len(sg)}) | 방향미분 부호 {np.mean(dsg) if dsg else np.nan:.3f} (n={len(dsg)}) | 원본주변 선택 {np.mean(sel_l):.3f} vs 무작위 {np.mean(rnd_l):.3f} 차 {m4:+.3f} [{l4:+.3f},{h4:+.3f}]")
        print(" ".join(out), flush=True)

if __name__ == "__main__":
    main()
