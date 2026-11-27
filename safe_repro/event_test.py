"""탐지기 점수가 '물리 이벤트'에 결합하는가, 그리고 이벤트 '이전'에 오르는가.

두 질문을 분리한다. 둘 다 순열검정으로 대조하는 이유는, 점수가 시간이 가면 오르는 데다
이벤트가 대체로 이르게 일어나서, 단조 증가하는 어떤 점수든(clock 포함) 이벤트에서 오르는 것처럼
보이기 때문이다. 순열은 이벤트 시점만 에피소드 사이에서 섞는다 -- 점수 궤적과 길이는 그대로다.

  (A) 결합  : 이벤트 호출 c0 를 0 으로 맞춰 평균한 뒤 (+1..+3) - (-3..-1) 상승폭
  (B) 선행  : c0 '미만' 구간 [c0-4, c0-1] 의 기울기. c0 의 관측은 이벤트 이후이므로 제외한다.
  (C) 예측력: 호출 k 의 점수만으로, '아직 사건이 안 일어난 실패(c0 > k)' 와 '성공' 을 가르는 AUROC.
              같은 k 끼리만 비교하므로 길이와 시간 드리프트가 상쇄된다 -- clock 이 정확히 0.500 으로
              나오는 것이 그 확인이다. (B) 는 '오르는가' 를, (C) 는 '구별되는가' 를 묻는다. 둘은 다르다:
              점수가 평평해도 실패 쪽이 꾸준히 높으면 (B) 는 음성, (C) 는 양성이 된다.

이벤트 = StateLogger 가 기록한 조건 중 가장 이른 것(C1 빈 파지 / C2 낙하 / C3 비표적 접촉 /
C4 물체 넘어짐 / C6 관절한계). 조건이 안 잡힌 실패 에피소드는 빠진다.

주의: 이 라벨은 '증상이 관측된 시점'이지 '원인이 시작된 시점'이 아니다. (B) 가 음성이라는 것은
라벨 기준 선행성이 없다는 뜻이지, 인과적 전조가 없다는 증명은 아니다.

    conda activate fasi
    python safe_repro/event_test.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DETS = ["Head T (suf_mean)", "SAFE-LSTM", "SAFE-MLP", "clock (시계)"]
DISP = {"Head T (suf_mean)": "Ours"}          # 저장된 CSV 의 이름은 그대로 두고 표시만 바꾼다
OFF = np.arange(-4, 5)
PRE = 4


def load():
    df = pd.read_csv(HERE / "figures/curves_val_unseen.csv.gz")
    ons = {}
    for line in open(HERE / "data/stage2_A/episodes.jsonl"):
        r = json.loads(line)
        o = [v for v in r["condition_onset_step"].values() if v is not None]
        if o:
            ons[(f"{r['suite']}/t{r['task']}", r["init"])] = min(o)
    Z, RAW = {}, {}
    for d in DETS:
        for (t, i), g in df[df.detector == d].groupby(["task", "init"]):
            g = g.sort_values("call")
            suc = bool(g.success.iloc[0])
            if len(g) < 6 or (not suc and (t, i) not in ons):
                continue
            sc = g.score.values.astype(float)
            sd = sc.std()
            # Z 는 (A)(B) 전용이라 실패만. RAW 는 (C) 가 성공도 써야 하므로 전부.
            if not suc:
                Z.setdefault(d, {})[(t, i)] = (sc - sc.mean()) / sd if sd > 1e-9 else None
            RAW.setdefault(d, {})[(t, i)] = (sc, float(g.thr.iloc[0]), g.env_step.values, suc)
    return Z, RAW, ons


def coupling(Z, d, keys, c0s):
    acc = [[] for _ in OFF]
    for k, c0 in zip(keys, c0s):
        z = Z[d].get(k)
        if z is None:
            continue
        for j, o in enumerate(OFF):
            if 0 <= c0 + o < len(z):
                acc[j].append(z[c0 + o])
    p = np.array([np.mean(a) if a else np.nan for a in acc])
    return np.nanmean(p[(OFF >= 1) & (OFF <= 3)]) - np.nanmean(p[(OFF >= -3) & (OFF <= -1)])


def lead(Z, d, keys, c0s):
    sl = []
    for k, c0 in zip(keys, c0s):
        z = Z[d].get(k)
        if z is None or c0 < PRE:
            continue
        w = z[max(0, c0 - PRE):c0]
        if len(w) >= 3:
            sl.append(np.polyfit(np.arange(len(w)), w, 1)[0])
    return np.mean(sl) if sl else np.nan


def pre_onset_auroc(RAW, ons, kmax=5, nboot=3000, nperm_rng=None):
    """(C) 호출별, 사건 이전 실패 vs 성공 AUROC + 부트스트랩 CI + task-macro."""
    rng = nperm_rng or np.random.default_rng(0)
    out = []
    print("\n=== (C) 호출 k 의 점수만으로 '사건 전 실패' vs '성공' ===")
    print("  * 표시는 95% CI 하한이 0.5 를 넘는 경우\n")
    for k in range(kmax):
        print(f"  --- k={k}  (env step {k * 10}) ---")
        for d in DETS:
            pos, neg, pt, nt = [], [], [], []
            for (t, i), (sc, _thr, _st, suc) in RAW[d].items():
                if k >= len(sc):
                    continue
                if suc:
                    neg.append(sc[k]); nt.append(t)
                elif (t, i) in ons and ons[(t, i)] // 10 > k:
                    pos.append(sc[k]); pt.append(t)
            pos, neg = np.asarray(pos), np.asarray(neg)
            if len(pos) < 5 or len(neg) < 5:
                continue
            a = _auroc(pos, neg)
            bs = np.array([_auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg)))
                           for _ in range(nboot)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            pt, nt = np.asarray(pt), np.asarray(nt)
            macro = float(np.nanmean([_auroc(pos[pt == t], neg[nt == t]) for t in np.unique(pt)]))
            print(f"    {DISP.get(d, d):<12s} pooled {a:.3f} [{lo:.3f}, {hi:.3f}]"
                  f"{'*' if lo > 0.5 else ' '}  task-macro {macro:.3f}"
                  f"   (실패 {len(pos)}, 성공 {len(neg)})")
            out.append(dict(group=f"사건전 k={k}", n=len(pos), detector=DISP.get(d, d),
                            auroc=a, lo=lo, hi=hi, macro=macro))
        print()
    return out


def _auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().values
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nperm", type=int, default=2000)
    ap.add_argument("--kmax", type=int, default=5, help="(C) 를 호출 0..kmax-1 에서 잰다")
    ap.add_argument("--out", default=str(HERE / "figures/event_test.csv"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    Z, RAW, ons = load()
    allk = sorted(Z[DETS[0]])
    groups = [("전체", allk)] + [(t, [k for k in allk if k[0] == t])
                                 for t in sorted({k[0] for k in allk})]
    rows = []
    for gname, keys in groups:
        if len(keys) < 8:
            continue
        c0 = np.array([ons[k] // 10 for k in keys])
        print(f"\n[{gname}]  실패 {len(keys)}개")
        print(f"  {'탐지기':<14s} {'(A) 결합 상승폭':>16s} {'p':>8s} "
              f"{'(B) 사건 전 기울기':>18s} {'p':>8s}")
        for d in DETS:
            a = coupling(Z, d, keys, c0)
            b = lead(Z, d, keys, c0)
            na = np.array([coupling(Z, d, keys, rng.permutation(c0)) for _ in range(args.nperm)])
            nb = np.array([lead(Z, d, keys, rng.permutation(c0)) for _ in range(args.nperm)])
            pa = (np.sum(na >= a) + 1) / (args.nperm + 1)
            pb = (np.sum(nb >= b) + 1) / (args.nperm + 1)
            print(f"  {DISP.get(d, d):<14s} {a:>16.3f} {pa:>8.4f} {b:>18.4f} {pb:>8.4f}")
            rows.append(dict(group=gname, n=len(keys), detector=DISP.get(d, d),
                             couple=a, couple_p=pa, pre_slope=b, pre_slope_p=pb))

    print("\n[첫 경보 시점 vs 사건 시점]")
    for d in DETS:
        lags = []
        for k in allk:
            sc, th, st, _ = RAW[d][k]
            h = np.nonzero(sc > th)[0]
            if len(h):
                lags.append(int(st[h[0]]) - ons[k])
        if not lags:
            print(f"  {DISP.get(d, d):<14s} 경보 없음")
            continue
        lags = np.array(lags)
        print(f"  {DISP.get(d, d):<14s} 경보 {len(lags):3d}건  지연 중앙 {np.median(lags):+6.1f} 스텝  "
              f"사건보다 먼저 {np.mean(lags < 0):.2f}")
        rows.append(dict(group="경보지연", n=len(lags), detector=DISP.get(d, d),
                         med_lag=float(np.median(lags)), frac_before=float(np.mean(lags < 0))))
    rows += pre_onset_auroc(RAW, ons, kmax=args.kmax, nperm_rng=rng)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
