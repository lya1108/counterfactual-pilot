"""혼합 후보 데이터로 교수님 설계 Predictor 학습: 현재 VLA latent(Prefix P6) + 후보 trajectory(50x7) -> Head T 미래 Failure Score.
후보: v2 π0.5 8개 + (성공 없던 상태) 1.5x 노이즈 π0.5 8개 + 스크립트 1개. trajectory: π0.5 는 계획 청크 50스텝, 스크립트는 실행 행동 앞 50스텝.
타깃(fold T 마다 H_{-T} 재계산): first = 후보 실행 후 첫 정책 호출 점수, mean = 롤아웃 전체 호출 평균. 호출 없는 후보는 학습 제외.
변형: with_scripted(스크립트 후보 포함 학습) / no_scripted(π0.5 후보만). λ∈{0,0.1,1}·epoch 내부 검증(학습 과제 3개).
평가(LOTO 18 fold x 시드 3): π0.5 후보 중 선택(테스트에서 실제 가능한 선택) 성공률 vs 무작위(귀무분포 시뮬레이션)·후보0·Oracle(π0.5),
  같은 상태 안 순위, 혼합 상태 첫 파지 구분, 스크립트 후보를 π0.5 실패 후보보다 낮게 보는 비율."""
import argparse, json, time
import numpy as np, pandas as pd, torch
from pathlib import Path
import tc_train_v2reg as RG
HERE = Path(__file__).resolve().parent; dev = "cuda"

def load():
    V2 = {json.loads(l)["order"]: json.loads(l) for l in (HERE / "results_tc_v2/full_e25/states.jsonl").read_text().splitlines() if l.strip()}
    MX = {json.loads(l)["order"]: json.loads(l) for l in (HERE / "results_tc_mixcand/full/states.jsonl").read_text().splitlines() if l.strip()}
    ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
    rows, T, P, LAT = [], [], [], []
    for o in sorted(set(V2) & set(MX)):
        old = np.load(HERE / ("results_tc_r3/full" if o in v20 else "results_tc_r4/full") / f"o{o:03d}.npz"); z2 = np.load(HERE / f"results_tc_v2/full_e25/o{o:03d}.npz")
        zm = np.load(HERE / f"results_tc_mixcand/full/o{o:03d}.npz"); p = np.load(HERE / f"results_tc_prefix/full/o{o:03d}.npz")["agg6144"]; task = V2[o]["task"]; trg = V2[o]["trigger"]
        for s in range(8):
            rows.append(dict(order=o, task=task, trigger=trg, cand=f"pi_{s}", kind="pi", y=int(V2[o]["result"][s].startswith("정상파지")))); T.append(old["cand_chunk"][s].reshape(-1)); P.append(p); LAT.append(z2[f"c{s}_lat"])
        for c in MX[o]["cands"]:
            n = c["name"]; tr = zm[f"{n}_chunk"] if n != "scripted" else zm[f"{n}_acts"]; tr = np.concatenate([tr, np.repeat(tr[-1:], 50 - len(tr), 0)]) if len(tr) < 50 else tr[:50]
            rows.append(dict(order=o, task=task, trigger=trg, cand=n, kind="scripted" if n == "scripted" else "pi", y=int(c["result"].startswith("정상파지")))); T.append(tr.reshape(-1)); P.append(p); LAT.append(zm[f"{n}_lat"])
    return pd.DataFrame(rows), dict(P6=np.array(P, np.float32), T=np.array(T, np.float32)), LAT

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args()
    D, F, LAT = load(); sidx = D.order.values; tasks = sorted(D.task.unique()); H = np.load(HERE / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    OUT = HERE / f"results_tc_mixtrain{'_smoke' if args.smoke else ''}"; OUT.mkdir(exist_ok=True); rows = []; sel = []; t0 = time.time()
    print(f"후보 {len(D)} (π0.5 {int((D.kind == 'pi').sum())}, 스크립트 {int((D.kind == 'scripted').sum())}) | 성공 π0.5 {int(D[D.kind == 'pi'].y.sum())}, 스크립트 {int(D[D.kind == 'scripted'].y.sum())}", flush=True)
    folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]
    for Tk in folds:
        h = H[Tk]; te = (D.task == Tk).values; trt = [t for t in tasks if t != Tk]
        tgt = {"first": np.array([RG.hs(h, L[0]) if len(L) else np.nan for L in LAT]), "mean": np.array([RG.hs(h, L).mean() if len(L) else np.nan for L in LAT])}
        for tn, y in tgt.items():
            for var in ("with_scripted", "no_scripted"):
                use = np.ones(len(D), bool) if var == "with_scripted" else (D.kind == "pi").values; tr = ~te & use
                for seed in seeds:
                    rng = np.random.default_rng(1000 * seed + tasks.index(Tk)); inner = set(rng.choice(trt, 3, replace=False)); va = tr & D.task.isin(inner).values; itr = tr & ~va
                    Xi, _ = RG.prep(F, ("P6", "T"), sidx, itr); best = []
                    for lam in RG.LAMS:
                        _, hist, _, _ = RG.fit(Xi, y, sidx, itr, lam, seed, va); ep, acc, mse = max(hist, key=lambda r: (np.nan_to_num(r[1], nan=-1), -r[2])); best.append((lam, ep, acc, mse))
                    lam, ep, _, _ = max(best, key=lambda b: (np.nan_to_num(b[2], nan=-1), -b[3])); sel.append(dict(fold=Tk, target=tn, var=var, seed=seed, lam=lam, epoch=ep))
                    X, prm = RG.prep(F, ("P6", "T"), sidx, tr); p, _, net, (ym, ys) = RG.fit(X, y, sidx, tr, lam, seed, epochs=ep)
                    for i in np.nonzero(te)[0]: rows.append(dict(fold=Tk, target=tn, var=var, seed=seed, order=int(sidx[i]), cand=D.cand[i], kind=D.kind[i], pred=float(p[i]), y_score=float(y[i]), y=int(D.y[i]), trigger=bool(D.trigger[i])))
                    if seed == 0: torch.save(dict(state=net.state_dict(), d=X.shape[1], prm={k: torch.tensor(np.asarray(v)) for k, v in prm.items()}, ym=float(ym), ys=float(ys)), OUT / f"model_{tn}_{var}_{Tk.replace('/', '_')}.pt")
        print(f"[{Tk}] ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False); json.dump(sel, open(OUT / "selection.json", "w"), indent=1); evaluate(OUT)

def evaluate(OUT):
    P = pd.read_csv(OUT / "predictions.csv"); rng = np.random.default_rng(0)
    for (tn, var), g in P.groupby(["target", "var"], sort=False):
        a = g.groupby(["order", "cand"], as_index=False).agg(pred=("pred", "mean"), ys=("y_score", "first"), y=("y", "first"), kind=("kind", "first"), tr=("trigger", "first"))
        pi = a[a.kind == "pi"]; picks, rnd, orc, c0, ga, ra, trg, scr = [], [], [], [], [], [], [], []
        for o, x in pi.groupby("order"):
            yv, pv, sv = x.y.values, x.pred.values, x.ys.values; picks.append(yv[np.argmin(pv)]); rnd.append(yv.mean()); orc.append(yv.max()); c0.append(x[x.cand == "pi_0"].y.iloc[0]); trg.append(x.tr.iloc[0])
            if 0 < yv.sum() < len(yv): s_, f_ = pv[yv == 1], pv[yv == 0]; ga.append(np.mean((s_[:, None] < f_[None]) + .5 * (s_[:, None] == f_[None])))
            m = np.isfinite(sv); d = sv[m][:, None] - sv[m][None]; e = pv[m][:, None] - pv[m][None]; k = np.triu(np.abs(d) >= 0.01, 1)
            if k.any(): ra.append(np.mean(np.sign(e[k]) == np.sign(d[k])))
            sc = a[(a.order == o) & (a.kind == "scripted")]
            if len(sc) and (yv == 0).any(): scr.append(np.mean(sc.pred.values[0] < pv[yv == 0]))
        picks, rnd, trg = np.array(picks, float), np.array(rnd), np.array(trg, bool); n = len(picks)
        Ys = [x.y.values for _, x in pi.groupby("order")]; null = np.array([np.mean([yy[rng.integers(len(yy))] for yy in Ys]) for _ in range(5000)])
        d = picks - rnd; ci = np.percentile(d[rng.choice(n, (5000, n))].mean(1), [2.5, 97.5])
        print(f"[{tn} | {var}] π0.5 후보 선택 {picks.mean():.3f} vs 무작위 {rnd.mean():.3f} 차 {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={(np.sum(null >= picks.mean()) + 1) / 5001:.4f} | 트리거 {picks[trg].mean():.3f} vs {rnd[trg].mean():.3f} "
              f"| 후보0 {np.mean(c0):.3f} Oracle {np.mean(orc):.3f} | 상태안 순위 {np.mean(ra):.3f} | 혼합({len(ga)}) 첫파지 구분 {np.mean(ga):.3f} | 스크립트<π0.5 실패후보 {np.mean(scr):.3f}")

if __name__ == "__main__":
    main()
