"""대조: '이 에피소드가 이미 실패 중' 이라는 정보로 갈리는 것인지 확인. 음성을 최종 실패 에피소드 안의 정상 사례로 제한.
또 과제별 표의 anchor 수를 (에피소드, anchor) 고유 단위로 다시 센다."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "results_types"; sys.argv = [sys.argv[0]]
exec(open(HERE / "type_risk.py").read().split("G = D[(D.type")[0])       # 함수·점수만 불러옴 (학습은 캐시 사용)
D["uid"] = D.task + "#" + D.init.astype(str) + "#" + D.aid.astype(str)
G = D[(D.type == "grasp") & (D.y >= 0)]; Dd = D[(D.type == "drop") & (D.y >= 0)].copy(); P_ = D[(D.type == "place") & (D.y >= 0)]
Dd["posrem"] = np.where(Dd.y == 1, pd.cut(Dd.rem, [0, 10, 20, 40, 1000], labels=["1~10", "11~20", "21~40", "41+"]).astype(str), "neg")
table(G[G.first_grasp & (G.success == 0)], ["task", "lb"], [10, 20, 30], "lb", "[대조] 헛파지, 첫 시도, 최종 실패 에피소드끼리만", "ctrl_grasp_first_failonly.csv")
table(Dd[Dd.success == 0], ["task", "db"], ["1~10", "11~20", "21~40", "41+"], "posrem", "[대조] 파지 후 이탈, 음성 = 최종 실패 에피소드의 정상 파지 구간", "ctrl_drop_failonly.csv")
table(P_[P_.success == 0], ["task", "lb"], [10, 20, 30], "lb", "[대조] 잘못 놓음, 음성 = 최종 실패 에피소드의 정상 내려놓기", "ctrl_place_failonly.csv")
print("\n과제별 anchor 수 (고유):")
for nm, g in (("헛파지", G), ("헛파지 첫 시도", G[G.first_grasp]), ("이탈", Dd), ("잘못놓음", P_)):
    c = g.groupby(["task", "y"]).uid.nunique().unstack(fill_value=0); c.columns = ["정상", "실패유형"]
    ok = c[(c.min(1) >= 5)]; print(f"  {nm}: 양쪽 5개 이상 과제 {len(ok)}개 / 실패유형 총 {int(c.실패유형.sum())}, 정상 총 {int(c.정상.sum())}; 실패유형이 있는 과제 {int((c.실패유형>0).sum())}")
    c.to_csv(OUT / f"counts_{nm.replace(' ', '_')}.csv")
