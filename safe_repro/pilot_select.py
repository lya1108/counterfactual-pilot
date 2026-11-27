"""파일럿 위험 상태 선정 (CPU, 온라인으로 판정 가능한 규칙만). 출력 results_pilot/selected_states.csv, selection_rates.csv
온라인 규칙: 아직 그리퍼를 한 번도 닫지 않았고, 그 호출의 계획 청크(실행된 샘플)가 10~19 스텝 뒤에 처음 닫으며(0~9 에는 안 닫음),
           Ours 점수 > θ 인 첫 호출.
θ: 평가 과제 A 를 뺀 19 과제에서, 첫 파지가 정상인 에피소드의 '규칙 대상 호출 최대 점수'의 90 백분위 (= 정상 첫 파지 오경보 10%).
   개발 과제 점수는 A·B 를 둘 다 뺀 중첩 모델 점수(results_detect/ours_nested.csv.gz). 평가 과제 점수는 기존 LOTO 점수.
정답 라벨(첫 파지 결과)은 선정에 쓰지 않고 사후 기록만 한다. 선정은 과제를 돌며 시드 고정 무작위로 한다.
"""
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_pilot"
C = pickle.load(open(HERE / "results_detect/episodes_cache.pkl", "rb"))
A = pd.read_csv(HERE / "results_types/anchors.csv"); FG = A[A.type == "grasp"].sort_values("t").groupby(["task", "init"]).first()
LO = pd.read_csv(HERE / "results_diag/loto1000_scores.csv"); NE = pd.read_csv(HERE / "results_detect/ours_nested.csv.gz")
own = {(t, i): g.sort_values("k").score.values for (t, i), g in LO.groupby(["task", "init"])}
nest = {(a, t, i): g.sort_values("k").score.values for (a, t, i), g in NE.groupby(["eval_task", "task", "init"])}
src = {}
for s in ("stage2_A", "stage3_A"):
    for l in (HERE / "data" / s / "episodes.jsonl").read_text().splitlines():
        if l.strip(): j = json.loads(l); src[(f"{j['suite']}/t{j['task']}", j["init"])] = (s, j["npz"])
elig = {}
for key, e in C.items():
    g, st, cs = e["g"], e["st"], e["cs"]; on = [i for i in range(1, len(g)) if g[i] > 0 and g[i - 1] <= 0]; tc = int(st[on[0]]) if on else 10**9
    act = np.load(HERE / "data" / src[key][0] / src[key][1])["actions"]
    ks = []
    for k, c in enumerate(cs):
        if c >= tc: break
        cl = np.where(act[k, :, 6] > 0)[0]
        if len(cl) and 10 <= cl[0] < 20: ks.append((k, int(cl[0])))
    elig[key] = (ks, tc)
first_res = lambda key: FG.result.get(key, "닫힘없음") if key in FG.index else "닫힘없음"
tasks = sorted({t for t, _ in C}); rows, rates = [], []
for A_ in tasks:
    dev_norm = [k for k in C if k[0] != A_ and first_res(k) == "정상파지" and elig[k][0]]
    mx = [max(nest[(A_, k[0], k[1])][kk] for kk, _ in elig[k][0]) for k in dev_norm]
    th = float(np.percentile(mx, 90))
    dev_bad = [k for k in C if k[0] != A_ and first_res(k) in ("빈손", "닫는중이탈") and elig[k][0]]
    rec = np.mean([max(nest[(A_, k[0], k[1])][kk] for kk, _ in elig[k][0]) > th for k in dev_bad])
    ev = [k for k in C if k[0] == A_]
    for k in ev:
        ks, tc = elig[k]; trig = next(((kk, pc) for kk, pc in ks if own[k][kk] > th), None)
        rows.append(dict(task=k[0], init=k[1], src=src[k][0], th=th, eligible_calls=len(ks), triggered=trig is not None, k_trig=trig[0] if trig else None,
                         c_trig=int(C[k]["cs"][trig[0]]) if trig else None, plan_close_in=trig[1] if trig else None, score=float(own[k][trig[0]]) if trig else None,
                         first_close=tc if tc < 10**9 else None, realized_lead=(tc - int(C[k]["cs"][trig[0]])) if trig and tc < 10**9 else None,
                         first_grasp_result=first_res(k), success=int(C[k]["success"])))
    R = pd.DataFrame([r for r in rows if r["task"] == A_]); n_ = R[R.first_grasp_result == "정상파지"]; b_ = R[R.first_grasp_result.isin(["빈손", "닫는중이탈"])]
    rates.append(dict(task=A_, th=th, dev_FA=0.10, dev_recall=rec, eval_FA=n_.triggered.mean() if len(n_) else np.nan, eval_recall=b_.triggered.mean() if len(b_) else np.nan,
                      n_norm=len(n_), n_bad=len(b_), n_trig=int(R.triggered.sum())))
R = pd.DataFrame(rows); T = pd.DataFrame(rates); T.to_csv(OUT / "selection_rates.csv", index=False); R.to_csv(OUT / "trigger_all.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).to_string(index=False))
tot_n = R[R.first_grasp_result == "정상파지"]; tot_b = R[R.first_grasp_result.isin(["빈손", "닫는중이탈"])]
print(f"\n평가 과제 합산: 정상 첫 파지 오경보 {int(tot_n.triggered.sum())}/{len(tot_n)} = {tot_n.triggered.mean():.3f}, 헛파지 첫 시도 Recall {int(tot_b.triggered.sum())}/{len(tot_b)} = {tot_b.triggered.mean():.3f}")
# 선정: 발동된 에피소드에서 과제를 돌며 1개씩 (시드 고정), 20개
rng = np.random.default_rng(2026); trig = R[R.triggered]; pool = {t: list(rng.permutation(g.index.values)) for t, g in trig.groupby("task")}
order = list(rng.permutation(sorted(pool))); sel = []
while len(sel) < 20 and any(pool.values()):
    for t in order:
        if pool[t] and len(sel) < 20: sel.append(pool[t].pop(0))
S = R.loc[sel].reset_index(drop=True); S.to_csv(OUT / "selected_states.csv", index=False)
print("\n선정 20개 (첫 3개가 검증용):"); print(S[["task", "init", "src", "k_trig", "c_trig", "plan_close_in", "score", "th", "realized_lead", "first_grasp_result", "success"]].round(2).to_string())
