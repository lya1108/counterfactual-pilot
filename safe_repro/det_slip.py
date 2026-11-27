"""실험 1. 물체 빠짐 Failure Detection 오프라인 평가. 학습 없음(임계값만 개발 과제에서 선택). 출력: results_detect/slip_*.
입력(실행 중 관측 가능): 그리퍼 명령(실행된 행동), 그리퍼 벌어짐(고유감각), Ours 점수(호출마다).  정답: det_events.py 의 접촉 기반 사건.
분할: 평가 과제 A 마다 나머지 19 과제를 개발 데이터로 두고 F1 이 최대인 임계값을 고른 뒤 A 에 한 번 적용.
      개발 과제의 Ours 점수는 A·B 를 모두 뺀 중첩 모델 점수(ours_nested.csv.gz), A 의 점수는 기존 LOTO 점수.
감지기 (모두 인과적):
  P      고유감각  : '닫힘' 명령 구간에서 벌어짐이 안정된 뒤(5 스텝 이후 3 스텝 변화 <0.5mm) 그 값보다 δ 이상 더 닫힌 상태가 2 스텝 연속 -> 경보 (구간당 1회)
  O_lvl  Ours      : 호출 점수가 θ 를 위로 넘는 순간
  O_d    Ours 변화 : 직전 호출 대비 점수 증가 > θ (30 스텝 불응기)
  P&O_d  결합      : P 경보 후 10 스텝 안의 첫 호출에서 Ours 증가 > θ 일 때 그 호출 시각에 경보
  P&O_l  결합      : 같은 방식, Ours 수준 > θ
  P|O_d  결합      : P(δ 단독 선택값) 경보와 O_d(θ 단독 선택값) 경보의 합집합 (10 스텝 안 중복 제거)
정답 일치: 빠짐 r 에 대해 r-5 <= 경보 <= r+30. 그 밖의 경보는 오경보.
"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_detect"; pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
PRE, W = 5, 30
import os
LABEL = os.environ.get("LABEL", "v1")      # v1: 접촉 기반 빠짐 전체 / drop: 손가락 접촉이 실제로 끊긴 빠짐만 (det_slip_label_check.py)
SFX = "" if LABEL == "v1" else "_" + LABEL
C = pickle.load(open(OUT / "episodes_cache.pkl", "rb"))
if LABEL == "drop":
    LC = pd.read_csv(OUT / "slip_label_check.csv"); held = {(r.task, r.init, r.r) for r in LC.itertuples() if r.판정 != "손에서 떨어짐"}
    for key, e in C.items():
        for x in e["ev"]:
            if x["type"] == "slip" and (key[0], key[1], x["r"]) in held: x["type"] = "supported"   # 정답에서 빼고, 근처 경보는 오경보로도 세지 않음
tasks = sorted({t for t, _ in C})
LO = pd.read_csv(HERE / "results_diag/loto1000_scores.csv"); NE = pd.read_csv(OUT / "ours_nested.csv.gz")
own = {(t, i): g.sort_values("k").score.values for (t, i), g in LO.groupby(["task", "init"])}
nest = {(a, t, i): g.sort_values("k").score.values for (a, t, i), g in NE.groupby(["eval_task", "task", "init"])}

def prop_runs(e):
    g, op, st = e["g"], e["op"], e["st"]; out = []
    d = np.diff(np.r_[0, (g > 0).astype(int), 0]); S, Eo = np.where(d == 1)[0], np.where(d == -1)[0]
    for s, en in zip(S, Eo):
        ts = next((t for t in range(s + 5, en) if t >= 3 and abs(op[t] - op[t - 3]) < 5e-4), None)
        if ts is None or en - ts < 3: continue
        dd = op[ts] - op[ts:en]; m2 = np.minimum(dd[1:], dd[:-1]); out.append((st[ts + 1:en], np.maximum.accumulate(m2)))
    return out
PR = {k: prop_runs(e) for k, e in C.items()}

def alarms(kind, key, sc, p):
    cs = C[key]["cs"]; a = []
    if kind in ("P", "P&O_d", "P&O_l", "P|O_d"):
        for ts, cm in PR[key]:
            i = np.searchsorted(cm, p["d"], side="right")
            if i < len(ts): a.append(int(ts[i]))
        if kind in ("P&O_d", "P&O_l"):
            b = []
            for t in a:
                k = int(np.searchsorted(cs, t))
                if k < len(cs) and cs[k] - t <= 10 and k < len(sc):
                    v = sc[k] - sc[k - 1] if (kind == "P&O_d" and k >= 1) else (sc[k] if kind == "P&O_l" else -np.inf)
                    if v > p["th"]: b.append(int(cs[k]))
            a = b
    if kind in ("O_lvl",):
        for k in range(len(sc)):
            if sc[k] > p["th"] and (k == 0 or sc[k - 1] <= p["th"]): a.append(int(cs[k]))
    if kind in ("O_d", "P|O_d"):
        last = -10**9; th = p["th2"] if kind == "P|O_d" else p["th"]
        for k in range(1, len(sc)):
            if sc[k] - sc[k - 1] > th and cs[k] - last > 30: a.append(int(cs[k])); last = cs[k]
    a = sorted(a)
    if kind == "P|O_d":
        b = []
        for t in a:
            if not b or t - b[-1] > 10: b.append(t)
        a = b
    return a

def score_ep(key, al):
    ev = C[key]["ev"]; slips = [e["r"] for e in ev if e["type"] == "slip"]; sup = [e["r"] for e in ev if e["type"] == "supported"]; used = set(); tp = fp = 0; dl = []
    for t in al:
        if any(r - PRE <= t <= r + W for r in sup) and not any(r - PRE <= t <= r + W for r in slips): continue
        m = [r for r in slips if r - PRE <= t <= r + W]
        if m:
            r = m[0]
            if r not in used: used.add(r); tp += 1; dl.append(t - r)
        else: fp += 1
    return tp, fp, len(slips) - len(used), dl

def evaluate(kind, keys, scf, p):
    TP = FP = FN = 0
    for key in keys:
        tp, fp, fn, _ = score_ep(key, alarms(kind, key, scf(key), p)); TP += tp; FP += fp; FN += fn
    return 2 * TP / max(2 * TP + FP + FN, 1)

def grid(kind, keys, scf):
    allsc = np.concatenate([scf(k) for k in keys]); dsc = np.concatenate([np.diff(scf(k)) for k in keys])
    D = [0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01, 0.015, 0.02]
    QL = np.quantile(allsc, np.linspace(0.3, 0.995, 25)); QD = np.quantile(dsc, np.linspace(0.3, 0.995, 25))
    if kind == "P": return [dict(d=d) for d in D]
    if kind == "O_lvl": return [dict(th=q) for q in QL]
    if kind == "O_d": return [dict(th=q) for q in QD]
    if kind == "P&O_d": return [dict(d=d, th=q) for d in D for q in np.r_[-np.inf, QD]]
    if kind == "P&O_l": return [dict(d=d, th=q) for d in D for q in np.r_[-np.inf, QL]]

KINDS = ["P", "O_lvl", "O_d", "P&O_d", "P&O_l", "P|O_d"]
rows, sel = [], []
for A in tasks:
    dev = [k for k in C if k[0] != A]; ev_ = [k for k in C if k[0] == A]
    sdev = lambda k: nest[(A, k[0], k[1])]; sev = lambda k: own[k]
    assert all(k[0] != A for k in dev)
    chosen = {}
    for kind in KINDS:
        if kind == "P|O_d": p = dict(d=chosen["P"]["d"], th2=chosen["O_d"]["th"])
        else:
            G_ = grid(kind, dev, sdev); f = [evaluate(kind, dev, sdev, q) for q in G_]; p = G_[int(np.argmax(f))]
        chosen[kind] = p; sel.append(dict(eval_task=A, kind=kind, **{k_: float(v) for k_, v in p.items()}, dev_F1=evaluate(kind, dev, sdev, p)))
        for key in ev_:
            al = alarms(kind, key, sev(key), p); tp, fp, fn, dl = score_ep(key, al); e = C[key]
            st_end = e["st"][-1]
            pl = [x for x in e["ev"] if x["type"] == "place_ok"]; tm = [x for x in e["ev"] if x["type"] == "terminal"]; wr = [x for x in e["ev"] if x["type"] == "wrong"]
            hold = [b for b in e["bouts"] if b["end"] in ("place_ok", "end_holding")]
            rows.append(dict(kind=kind, task=key[0], init=key[1], success=e["success"], TP=tp, FP=fp, FN=fn, delay=dl, n_alarm=len(al), steps=int(st_end),
                             n_place=len(pl) + len(tm), fa_place=sum(any(x["r"] - PRE <= t <= x["r"] + W for t in al) for x in pl) + sum(any(t >= x["t_open"] - PRE for t in al) for x in tm),
                             n_hold=len(hold), fa_hold=sum(any(b["s"] <= t <= (b["r"] if b["r"] else st_end) - PRE - 1 for t in al) for b in hold),
                             n_wrong=len(wr), hit_wrong=sum(any(x["r"] - PRE <= t <= x["r"] + W for t in al) for x in wr)))
    print(A, {k: round(s["dev_F1"], 3) for k, s in zip(KINDS, sel[-6:])}, flush=True)
R = pd.DataFrame(rows); R.to_pickle(OUT / f"slip_episode_results{SFX}.pkl"); pd.DataFrame(sel).to_csv(OUT / f"slip_thresholds{SFX}.csv", index=False)

def wilson(k, n):
    if n == 0: return (np.nan, np.nan)
    z = 1.96; p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h
def summ(g):
    TP, FP, FN = g.TP.sum(), g.FP.sum(), g.FN.sum(); dl = np.concatenate([np.array(x, float) for x in g.delay]) if len(g) else np.array([])
    pr, rc = TP / max(TP + FP, 1), TP / max(TP + FN, 1); s = g[g.success == 1]
    return dict(빠짐=int(TP + FN), TP=int(TP), FP=int(FP), Precision=f"{pr:.2f} [{wilson(TP, TP+FP)[0]:.2f},{wilson(TP, TP+FP)[1]:.2f}]", Recall=f"{rc:.2f} [{wilson(TP, TP+FN)[0]:.2f},{wilson(TP, TP+FN)[1]:.2f}]",
                F1=round(2 * TP / max(2 * TP + FP + FN, 1), 3), 정상내려놓기_오경보=f"{g.fa_place.sum()}/{g.n_place.sum()} ({g.fa_place.sum()/max(g.n_place.sum(),1):.3f})",
                정상파지중_오경보=f"{g.fa_hold.sum()}/{g.n_hold.sum()} ({g.fa_hold.sum()/max(g.n_hold.sum(),1):.3f})", 성공ep_경보율=round((s.n_alarm > 0).mean(), 3),
                오경보_1000스텝당=round(1000 * FP / g.steps.sum(), 2), 지연_중앙=np.median(dl) if len(dl) else np.nan, 지연_q25_q75=f"{np.percentile(dl,25):.0f}/{np.percentile(dl,75):.0f}" if len(dl) else "",
                잘못놓음근처_경보=f"{g.hit_wrong.sum()}/{g.n_wrong.sum()}")
print("\n===== 전체 (20 과제, 과제마다 그 과제를 뺀 개발 데이터로 고른 임계값) =====")
T = pd.DataFrame({k: summ(R[R.kind == k]) for k in KINDS}).T; print(T.to_string()); T.to_csv(OUT / f"slip_overall{SFX}.csv")
print("\n===== 과제별 (P / O_d / P&O_d): 빠짐 수, Recall, Precision, 정상 내려놓기 오경보, 지연 중앙 =====")
rows = []
for t in tasks:
    row = dict(task=t.replace("libero_", ""))
    for k in ("P", "O_d", "P&O_d"):
        g = R[(R.kind == k) & (R.task == t)]; s = summ(g); row["빠짐"] = s["빠짐"]
        row[f"{k} R"] = f"{s['TP']}/{s['빠짐']}"; row[f"{k} P"] = f"{s['TP']}/{s['TP']+s['FP']}"; row[f"{k} 내려놓기FA"] = s["정상내려놓기_오경보"].split(" ")[0]; row[f"{k} 지연"] = s["지연_중앙"]
    rows.append(row)
T = pd.DataFrame(rows); print(T.to_string(index=False)); T.to_csv(OUT / f"slip_pertask{SFX}.csv", index=False)
print("\n선택된 임계값 범위:"); S = pd.DataFrame(sel); print(S.groupby("kind")[["d", "th", "dev_F1"]].agg(["min", "median", "max"]).round(4).to_string())
