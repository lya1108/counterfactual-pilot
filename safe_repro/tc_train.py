"""Trajectory-Conditioned Failure Predictor 학습·평가 (LOTO 18 fold x 시드 3). 출력 results_tc_train/.
타깃: +10 미래 Ours 점수(R=3 평균). fold T 에서는 학습·평가 상태 모두 H_{-T}(과제 T 제외 LOTO 헤드)로 저장 fut_latent 에서 재계산.
Ours 기준 점수도 같은 H_{-T} 로 후보 latent 에서 계산. (검증: 평가 상태 재계산값 = 저장값)
입력: Lstate=cand_latent[0](8후보 공통; 단, 후보0 의 행동 생성 과정 latent), Lcand=cand_latent[s], T=cand_chunk(50x7), T10=앞 10스텝.
손실: MSE + λ·상태 내 RankNet(+10 타깃 순서; |Δy|<0.01 쌍 제외, 가중 min(|Δy|/0.05,1)), λ∈{0,0.1,1}.
λ·epoch 선택: 학습 과제 중 3개를 내부 검증으로(평가 과제 미사용). epoch=내부검증 MSE 최소, λ=그 epoch 에서 내부검증 상태 내 쌍별 순위 정확도 최대.
실제 첫 파지 성공은 평가에만 쓴다.
"""
import argparse, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_tc_train"; OUT.mkdir(exist_ok=True); dev = "cuda"
LAMS = (0.0, 0.1, 1.0); TAU, WSCALE, EPOCHS, EVAL_EVERY, N_INNER = 0.01, 0.05, 400, 20, 3
CONFIGS = {"Lstate": ("Lstate",), "Lcand": ("Lcand",), "T": ("T",), "Lstate+T": ("Lstate", "T"), "Lcand+T": ("Lcand", "T"), "Lstate+T10": ("Lstate", "T10")}

def load():
    C = pd.read_csv(HERE / "results_tc_r4/analysis/candidates_summary.csv").sort_values(["order", "cand"]).reset_index(drop=True)
    ST = pd.read_csv(HERE / "results_tc_r3/state_status.csv"); v20 = set(ST[ST.status == "사용 가능(수집 완료)"].order)
    ch, lc, fl = [], [], []
    for o in C.order.unique():
        z = np.load(HERE / ("results_tc_r3/full" if o in v20 else "results_tc_r4/full") / f"o{o:03d}.npz")
        ch.append(z["cand_chunk"]); lc.append(z["cand_latent"]); fl.append(z["fut_latent"])
    return C, np.concatenate(ch), np.concatenate(lc), np.concatenate(fl)  # (N,50,7) (N,1024) (N,R,3,1024)

def head_score(h, x): return ((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + np.float32(h["b"])

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__(); self.f = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))
    def forward(self, x): return self.f(x)[:, 0]

def pairs_of(state_idx, y):
    """같은 상태 안 쌍 (i,j), y_i>y_j 순서, |Δy|>=TAU, 가중."""
    I, J, W = [], [], []
    for s in np.unique(state_idx):
        ix = np.nonzero(state_idx == s)[0]
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                i, j = ix[a], ix[b]; d = y[i] - y[j]
                if abs(d) < TAU: continue
                if d < 0: i, j = j, i
                I.append(i); J.append(j); W.append(min(abs(d) / WSCALE, 1.0))
    return np.array(I, int), np.array(J, int), np.array(W, np.float32)

def within_pair_acc(state_idx, y, p):
    acc = []
    for s in np.unique(state_idx):
        ix = np.nonzero(state_idx == s)[0]; v = []
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                d = y[ix[a]] - y[ix[b]]
                if abs(d) < TAU: continue
                e = p[ix[a]] - p[ix[b]]; v.append(0.5 if e == 0 else float(np.sign(e) == np.sign(d)))
        if v: acc.append(np.mean(v))
    return float(np.mean(acc)) if acc else np.nan

def fit(Xtr, ytr, str_, lam, seed, Xva=None, yva=None, sva=None, epochs=EPOCHS):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; ym, ys = ytr.mean(), ytr.std() + 1e-6
    X = torch.tensor((Xtr - mu) / sd, device=dev); Y = torch.tensor((ytr - ym) / ys, device=dev)
    I, J, W = pairs_of(str_, ytr); I, J, W = (torch.tensor(a, device=dev) for a in (I, J, W))
    net = MLP(X.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); hist = []
    Xv = torch.tensor((Xva - mu) / sd, device=dev) if Xva is not None else None
    for ep in range(1, epochs + 1):
        net.train(); p = net(X); loss = ((p - Y) ** 2).mean()
        if lam > 0 and len(I): loss = loss + lam * (W * nn.functional.softplus(-(p[I] - p[J]))).sum() / W.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if Xv is not None and ep % EVAL_EVERY == 0:
            net.eval()
            with torch.no_grad(): pv = net(Xv).cpu().numpy() * ys + ym
            hist.append((ep, float(((pv - yva) ** 2).mean()), within_pair_acc(sva, yva, pv)))
    net.eval()
    pred = lambda Xe: (net(torch.tensor((Xe - mu) / sd, device=dev)).detach().cpu().numpy() * ys + ym)
    return pred, hist

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--configs", default=",".join(CONFIGS)); ap.add_argument("--horizons", default="0")
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--tag", default="main"); args = ap.parse_args()
    C, CH, LC, FL = load(); H = np.load(HERE / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    N = len(C); sidx = C.order.values; tasks = sorted(C.task.unique()); st_of = C.groupby("order").cumcount().values
    first = np.array([np.nonzero(sidx == o)[0][0] for o in sidx])  # 같은 상태 후보0 행 인덱스
    feats = dict(Lstate=LC[first], Lcand=LC, T=CH.reshape(N, -1), T10=CH[:, :10].reshape(N, -1))
    folds = tasks[:1] if args.smoke else tasks; seeds = [int(s) for s in args.seeds.split(",")][: 1 if args.smoke else None]
    cfgs = args.configs.split(","); hz = [int(h) for h in args.horizons.split(",")]
    rows, ver, sel_log = [], [], []; t0 = time.time()
    for T in folds:
        h = H[T]; te = (C.task == T).values; tr = ~te
        # 타깃·Ours 기준 점수: 같은 헤드 H_{-T}
        Yall = {k: head_score(h, FL[:, :, k]).mean(1) for k in (0, 1, 2)}; ours = head_score(h, LC)
        ver.append(dict(fold=T, head_key=T, n_test_states=int(C[te].order.nunique()), n_train_states=int(C[tr].order.nunique()),
                        test_target10_vs_stored_max=float(np.abs(Yall[0][te] - C["s+10"].values[te]).max()),
                        test_target20_vs_stored_max=float(np.abs(Yall[1][te] - C["s+20"].values[te]).max()),
                        test_target30_vs_stored_max=float(np.abs(Yall[2][te] - C["s+30"].values[te]).max()),
                        test_ours_vs_stored_score_now_max=float(np.abs(ours[te] - C["snow"].values[te]).max()),
                        train_target_changed_mean=float(np.abs(Yall[0][tr] - C["s+10"].values[tr]).mean())))
        trt = [t for t in tasks if t != T]
        for k in hz:
            y = Yall[k]
            for cfg in cfgs:
                X = np.concatenate([feats[f] for f in CONFIGS[cfg]], 1).astype(np.float32)
                for seed in seeds:
                    rng = np.random.default_rng(1000 * seed + tasks.index(T)); inner = set(rng.choice(trt, N_INNER, replace=False))
                    va = tr & C.task.isin(inner).values; itr = tr & ~va
                    best = []
                    for lam in LAMS:
                        _, hist = fit(X[itr], y[itr], sidx[itr], lam, seed, X[va], y[va], sidx[va])
                        ep, mse, acc = min(hist, key=lambda r: r[1]); best.append((lam, ep, mse, acc))
                    lam_s, ep_s, _, _ = max(best, key=lambda r: (np.nan_to_num(r[3], nan=-1), -r[2]))
                    sel_log.append(dict(fold=T, horizon=k, config=cfg, seed=seed, inner_tasks=sorted(inner), chosen_lambda=lam_s, chosen_epoch=ep_s,
                                        inner_results=[dict(lam=b[0], epoch=b[1], val_mse=b[2], val_pair_acc=b[3]) for b in best]))
                    for lam in LAMS:  # 각 λ 최종 모델(학습 과제 전체, 내부검증으로 정한 epoch) -- 평가 과제는 선택에 쓰지 않음
                        ep = [b[1] for b in best if b[0] == lam][0]
                        pred, _ = fit(X[tr], y[tr], sidx[tr], lam, seed, epochs=ep)
                        p = pred(X[te])
                        for i, pi in zip(np.nonzero(te)[0], p):
                            rows.append(dict(fold=T, horizon=k, config=cfg, seed=seed, lam=lam, selected=lam == lam_s, row=int(i), order=int(sidx[i]), cand=int(C.cand[i]),
                                             pred=float(pi), target=float(y[i]), ours=float(ours[i]), y_grasp=int(C.y[i]), trigger=bool(C.trigger[i])))
            print(f"[{T}] h{k} 완료 ({time.time() - t0:.0f}s)", flush=True)
    sub = OUT / (("smoke_" if args.smoke else "") + args.tag); sub.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(sub / "predictions.csv", index=False); pd.DataFrame(ver).to_csv(sub / "head_verification.csv", index=False)
    json.dump(sel_log, open(sub / "lambda_selection.json", "w"), ensure_ascii=False, indent=1)
    V = pd.DataFrame(ver); print("검증: 평가 타깃 vs 저장 최대차", V[["test_target10_vs_stored_max", "test_target20_vs_stored_max", "test_target30_vs_stored_max"]].max().max(),
                               "| Ours vs 저장 score_now 최대차", V.test_ours_vs_stored_score_now_max.max(), "| 학습 타깃 평균 변화", round(V.train_target_changed_mean.mean(), 4))
    print(f"총 {time.time() - t0:.0f}s -> {sub}")

if __name__ == "__main__":
    main()
