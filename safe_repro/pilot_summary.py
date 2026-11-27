"""Best-of-4 파일럿 집계 (results_pilot3/pilot_results.jsonl -> summary.csv, states.csv). 계산만 한다."""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_pilot3"; pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
R = [json.loads(l) for l in (OUT / "pilot_results.jsonl").read_text().splitlines()]
ok = lambda x: x.startswith("정상파지"); FAIL = ("빈손", "닫는중이탈", "접촉만")
E_ = pd.DataFrame([r for r in R if r["status"] != "평가"])
print(f"재생 검증 {len(R)}개: 평가 {sum(r['status']=='평가' for r in R)}, 제외 {len(E_)}")
if len(E_): print(E_[["i", "task", "init", "stored_first_grasp_fullep", "replay_eef_dev", "replay_act_dev", "replay_first_mismatch_step", "reason"]].to_string(index=False)); E_.to_csv(OUT / "excluded.csv", index=False)
V = [r for r in R if r["status"] == "평가"]; rows = []
for r in V:
    res = r["results"]; b = res["0i"]
    for cond in ("i", "ii"):
        c = [res[f"{s}{cond}"] for s in range(4)]
        rows.append(dict(i=r["i"], task=r["task"], init=r["init"], cond=cond, score=r["score"], base=b, cands=" / ".join(c[1:]),
                         base_ok=ok(b), random_ok=ok(c[r["random_pick"]]), random_exp=np.mean([ok(x) for x in c]), oracle_ok=any(ok(x) for x in c),
                         base_kind=("실제 헛파지" if b in FAIL else "창 안 닫힘없음" if b == "닫힘없음" else "정상파지"),
                         rescued=(not ok(b)) and any(ok(x) for x in c[1:]), worse_alt=ok(b) and not all(ok(x) for x in c[1:]),
                         n_distinct=len(set(c)), L2_10=float(np.median(r["pair_L2_first10"])), L2_10_base=float(np.mean(r["pair_L2_first10"][:3])),
                         grip_split=len(set(r["cand_grip_first10_closes"])) > 1, plan_close=str(r["plan_close_idx"])))
D = pd.DataFrame(rows); D.to_csv(OUT / "states.csv", index=False); n = D.i.nunique()
print(f"\n유효 상태 {n}개, 과제별:", D[D.cond == "i"].task.value_counts().to_dict())
print("기본 후보 결과:", D[D.cond == "i"].base.value_counts().to_dict())
S = []
for cond, g in D.groupby("cond"):
    S.append(dict(조건={"i": "앞 10스텝만 교체", "ii": "후보 시드 유지"}[cond], 상태=len(g), Baseline=f"{int(g.base_ok.sum())}/{len(g)}", Random_of_4=f"{int(g.random_ok.sum())}/{len(g)}",
                  Random_기대값=round(g.random_exp.mean(), 3), Oracle=f"{int(g.oracle_ok.sum())}/{len(g)}",
                  구조_실제헛파지=f"{int((g.rescued & (g.base_kind == '실제 헛파지')).sum())}/{int((g.base_kind == '실제 헛파지').sum())}",
                  구조_창안닫힘없음=f"{int((g.rescued & (g.base_kind == '창 안 닫힘없음')).sum())}/{int((g.base_kind == '창 안 닫힘없음').sum())}",
                  기본성공인데_다른후보실패=f"{int(g.worse_alt.sum())}/{int(g.base_ok.sum())}"))
T = pd.DataFrame(S); print("\n" + T.to_string(index=False)); T.to_csv(OUT / "summary.csv", index=False)
print("\n상태별:"); print(D[["i", "task", "init", "cond", "score", "base", "cands", "rescued", "n_distinct", "L2_10", "grip_split"]].round(2).to_string(index=False))
g = D[D.cond == "i"]
print(f"\n후보 다양성: 앞 10스텝 후보 간 L2 중앙 {g.L2_10.median():.2f} (범위 {g.L2_10.min():.2f}~{g.L2_10.max():.2f}); 앞 10스텝 그리퍼 결정이 후보마다 갈린 상태 {int(g.grip_split.sum())}/{len(g)}")
for cond in ("i", "ii"):
    h = D[D.cond == cond]; print(f"[{cond}] 결과 종류가 2개 이상인 상태 {int((h.n_distinct > 1).sum())}/{len(h)}; 결과가 갈린 상태의 L2 중앙 {h[h.n_distinct > 1].L2_10.median():.2f} vs 안 갈린 상태 {h[h.n_distinct == 1].L2_10.median():.2f}")
    print(f"     위험 점수: 구조 사례 {h[h.rescued].score.round(2).tolist()} / 그 외 실패 상태 {h[~h.base_ok & ~h.rescued].score.round(2).tolist()} / 기본 성공 {h[h.base_ok].score.round(2).tolist()}")
