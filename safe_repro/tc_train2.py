"""Prefix Latent + Trajectory: absolute / residual +10 미래 Ours 점수 예측 (LOTO 18 fold x 시드 3). 출력 results_tc_train2/.
tc_train.py 의 fit/MLP/쌍 정의를 그대로 사용(λ∈{0,0.1,1}, 학습 과제 3개 내부 검증으로 epoch·λ 선택).
타깃: fold T 마다 H_{-T} 로 저장 fut_latent 에서 재계산(R=3 평균).
residual 타깃 = y - 같은 상태 8후보 평균(학습용으로만 계산). 추론·평가에는 실제 미래 점수 평균을 쓰지 않음:
  선택은 상태 안 argmin(상태 평균 불필요), 절댓값 복원은 학습된 상태 수준 모델(P6 absolute) 예측 + residual 예측.
  주의: residual 타깃은 후보 집합 구성(같은 상태 8후보)에 의존한다.
입력: P6 = prefix agg6144, P2 = agg2048 (학습 fold 상태들로만 표준화 후 PCA 128차원), T = 후보 청크(350),
  Tc = 상태 내 후보 평균을 뺀 청크(후보 집합 의존), Lstate/Lcand = 기존 suf_mean.
"""
import argparse, json, time
import numpy as np, pandas as pd, torch
from pathlib import Path
import tc_train as TT
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_tc_train2"; OUT.mkdir(exist_ok=True); NPC = 128
CONFIGS = {  # name: (inputs, target_kind)
    "P6": (("P6",), "abs"), "P2": (("P2",), "abs"), "P6+T": (("P6", "T"), "abs"), "P2+T": (("P2", "T"), "abs"),
    "P6+T|res": (("P6", "T"), "res"), "P2+T|res": (("P2", "T"), "res"), "T|res": (("T",), "res"), "Tc|res": (("Tc",), "res"),
    "P6+Tc|res": (("P6", "Tc"), "res"), "Lstate+T|res": (("Lstate", "T"), "res"), "Lcand+T|res": (("Lcand", "T"), "res")}

def pca_fit(Xs):
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-6; Z = (Xs - mu) / sd
    U, S, Vt = np.linalg.svd(Z, full_matrices=False); k = min(NPC, len(Xs) - 1); return lambda X: ((X - mu) / sd) @ Vt[:k].T

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--configs", default=",".join(CONFIGS)); args = ap.parse_args()
    C, CH, LC, FL = TT.load(); H = np.load(HERE / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    N = len(C); sidx = C.order.values; tasks = sorted(C.task.unique())
    PX = {o: np.load(HERE / f"results_tc_prefix/full/o{o:03d}.npz") for o in np.unique(sidx)}
    P6 = np.stack([PX[o]["agg6144"] for o in sidx]); P2 = np.stack([PX[o]["agg2048"] for o in sidx])
    first = np.array([np.nonzero(sidx == o)[0][0] for o in sidx]); Tflat = CH.reshape(N, -1)
    Tc = Tflat - pd.DataFrame(Tflat).groupby(sidx).transform("mean").values
    base = dict(T=Tflat, Tc=Tc, Lstate=LC[first], Lcand=LC)
    def build(names, fitmask):
        parts = []
        for n in names:
            if n in ("P6", "P2"):
                X = P6 if n == "P6" else P2; u = np.unique(sidx[fitmask]); rows = np.array([np.nonzero(sidx == o)[0][0] for o in u])
                parts.append(pca_fit(X[rows])(X))  # 학습(또는 내부학습) 상태들로만 표준화·PCA
            else: parts.append(base[n])
        return np.concatenate(parts, 1).astype(np.float32)
    folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]; cfgs = args.configs.split(",")
    rows, ver, sel = [], [], []; t0 = time.time()
    for T in folds:
        h = H[T]; te = (C.task == T).values; tr = ~te
        y = TT.head_score(h, FL[:, :, 0]).mean(1); ours = TT.head_score(h, LC)
        yres = y - pd.Series(y).groupby(sidx).transform("mean").values
        ver.append(dict(fold=T, test_target_vs_stored=float(np.abs(y[te] - C["s+10"].values[te]).max()), test_ours_vs_stored=float(np.abs(ours[te] - C["snow"].values[te]).max())))
        trt = [t for t in tasks if t != T]
        for cfg in cfgs:
            names, kind = CONFIGS[cfg]; yt = y if kind == "abs" else yres
            for seed in seeds:
                rng = np.random.default_rng(1000 * seed + tasks.index(T)); inner = set(rng.choice(trt, TT.N_INNER, replace=False))
                va = tr & C.task.isin(inner).values; itr = tr & ~va; Xi = build(names, itr); best = []
                for lam in TT.LAMS:
                    _, hist = TT.fit(Xi[itr], yt[itr], sidx[itr], lam, seed, Xi[va], yt[va], sidx[va])
                    ep, mse, acc = min(hist, key=lambda r: r[1]); best.append((lam, ep, mse, acc))
                lam_s = max(best, key=lambda r: (np.nan_to_num(r[3], nan=-1), -r[2]))[0]
                sel.append(dict(fold=T, config=cfg, seed=seed, inner_tasks=sorted(inner), chosen_lambda=lam_s, inner_results=[dict(lam=b[0], epoch=b[1], val_mse=b[2], val_pair_acc=b[3]) for b in best]))
                Xf = build(names, tr)
                for lam, ep, _, _ in best:
                    pred, _ = TT.fit(Xf[tr], yt[tr], sidx[tr], lam, seed, epochs=ep); p = pred(Xf[te])
                    for i, pi in zip(np.nonzero(te)[0], p):
                        rows.append(dict(fold=T, config=cfg, kind=kind, seed=seed, lam=lam, selected=lam == lam_s, order=int(sidx[i]), cand=int(C.cand[i]), pred=float(pi),
                                         target=float(y[i]), target_res=float(yres[i]), ours=float(ours[i]), y_grasp=int(C.y[i]), trigger=bool(C.trigger[i])))
        print(f"[{T}] 완료 ({time.time() - t0:.0f}s)", flush=True)
    sub = OUT / ("smoke" if args.smoke else "main"); sub.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(sub / "predictions.csv", index=False); pd.DataFrame(ver).to_csv(sub / "head_verification.csv", index=False)
    json.dump(sel, open(sub / "lambda_selection.json", "w"), ensure_ascii=False, indent=1)
    V = pd.DataFrame(ver); print("검증: 평가 타깃 vs 저장 최대차", V.test_target_vs_stored.max(), "| Ours vs 저장 최대차", V.test_ours_vs_stored.max(), f"| 총 {time.time() - t0:.0f}s -> {sub}")

if __name__ == "__main__":
    main()
