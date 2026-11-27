"""파지 이후 전용 실패 예측 헤드의 20-task LOTO. π0.5 고정, 헤드만 학습. 기존 파일·결과 수정 없음 (출력: results_post/).

설계는 평가 전에 고정했고 변형을 고르지 않는다 (전부 보고).
  학습 행   = 뺀 과제를 제외한 19 과제의, 첫 파지 이후·놓기 이전·그 시점에 잡고 있는 호출.
  양성/음성 = '잡았다놓침' 최종 실패 중 첫 놓음이 정상 내려놓기가 아닌 것 / 최종 성공.  (못잡음·잡은채미완료 실패는 이 헤드의 대상이 아니라 제외)
  헤드      = Ours 와 동일 (Linear(1024,1), 학습분 표준화, 클래스 가중 BCE, Adam lr 1e-2, wd 1.0, 300 epoch, seed 0)
  변형      = raw     : 표준화만
              center  : 학습 과제의 (과제, 호출번호) 칸 평균을 빼고 학습 -> 과제·시점 차이를 못 쓰고 같은 칸 안 차이만 학습.
                        평가는 같은 (과제, 호출번호) 쌍만 세므로 칸 평균 이동에 불변 -> 평가 과제 통계를 전혀 쓰지 않는다.
  양성 범위 = all / slip(닫힌 채 빠짐만) / place(열어서 잘못 놓음만)
  놓는 방식 라벨은 학습 과제의 것만 학습에 쓰고, 평가 과제의 것은 채점에만 쓴다.
"""
import os, sys, json
from pathlib import Path
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", Path.home() / "yuna/xattn_detector"): sys.path.insert(0, str(p))
import pre_improve as PI
DG, OUT = HERE / "results_diag", HERE / "results_post"; rng = np.random.default_rng(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50)

C = pd.read_csv(DG / "grasp_calls.csv"); E = pd.read_csv(DG / "grasp_episodes.csv"); K = pd.read_csv(DG / "grasp_release_kind.csv")[["task", "init", "kind"]]
sc = pd.read_csv(DG / "loto1000_scores.csv")[["task", "init", "k", "score"]].rename(columns={"score": "Ours"})
C = C.merge(E[["task", "init", "fail", "stage", "t_rel", "goal15", "rehold"]], on=["task", "init"]).merge(K, on=["task", "init"], how="left").merge(sc, on=["task", "init", "k"])
C["rem"] = C.t_rel - C.c; C["pre"] = C.t_rel.isna() | (C.c < C.t_rel)
RL = pd.read_csv(HERE / "results_regrasp/release_labels.csv")[["task", "init", "placed_ok"]]      # 첫 놓음이 정상 내려놓기였던 실패(2목표 과제)는 '놓침' 이 아니므로 제외
C = C.merge(RL, on=["task", "init"], how="left"); C["placed_ok"] = C.placed_ok.fillna(False).astype(bool)
C["y"] = np.where((C.fail == 1) & (C.stage == "잡았다놓침") & ~C.placed_ok, 1, np.where(C.fail == 0, 0, -1))
S = C[(C.y >= 0) & C.hold & C.pre].reset_index(drop=True)
S["kind"] = np.where(S.y == 1, S.kind.map({"닫힌 채 빠짐": "slip", "그리퍼를 열어 놓음": "place"}), "succ"); S["d"] = (10 * np.ceil(S.since / 10)).astype(int)
paths = {}
for src in ("stage2_A", "stage3_A"):
    for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
        if l.strip(): j = json.loads(l); paths[(f"{j['suite']}/t{j['task']}", j["init"])] = HERE / "data" / src / j["npz"]
lat = {key: np.load(paths[key])["suf_mean"].astype(np.float32) for key in set(zip(S.task, S.init))}
Xall = np.stack([lat[(t, i)][k] for t, i, k in zip(S.task, S.init, S.k)])
print(f"행 {len(S)}: 실패 에피소드 {S[S.y==1].drop_duplicates(['task','init']).shape[0]} (빠짐 {S[S.kind=='slip'].drop_duplicates(['task','init']).shape[0]}, 잘못놓음 {S[S.kind=='place'].drop_duplicates(['task','init']).shape[0]}), 성공 에피소드 {S[S.y==0].drop_duplicates(['task','init']).shape[0]}")

cache = OUT / "post_scores.csv"
if not cache.exists():
    tasks = sorted(S.task.unique()); leak = []
    for v in ("raw", "center"):
        for pos in ("all", "slip", "place"): S[f"H_{v}_{pos}"] = np.nan
    for t in tasks:
        te = (S.task == t).values
        for pos in ("all", "slip", "place"):
            tr = (~te) & ((S.y == 0) | (S.kind == pos) | (pos == "all")).values
            Xtr, ytr = Xall[tr], S.y.values[tr].astype(np.float32); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            leak.append((t, pos, S.task[tr].nunique(), t in set(S.task[tr]), int(tr.sum()), int(ytr.sum())))
            Z = (Xtr - mu) / sd
            for v in ("raw", "center"):
                Zv = Z
                if v == "center":
                    g = S[tr].groupby(["task", "k"]).ngroup().values; Zv = Z.copy()
                    for c_ in np.unique(g): Zv[g == c_] -= Z[g == c_].mean(0)
                net = PI.fit_linear(Zv.astype(np.float32), ytr, np.ones(len(ytr), np.float32), 1.0, 0, dev)
                with torch.no_grad(): S.loc[te, f"H_{v}_{pos}"] = net(torch.from_numpy((Xall[te] - mu) / sd).to(dev))[:, 0].cpu().numpy()
    L = pd.DataFrame(leak, columns=["뺀과제", "양성범위", "학습과제수", "뺀과제가_학습에", "학습행", "학습양성행"]); L.to_csv(OUT / "post_leak_check.csv", index=False)
    print(f"[누수 점검] 학습 과제 수 {sorted(set(L.학습과제수))}, 뺀 과제가 학습에 포함 {int(L.뺀과제가_학습에.sum())}건, 표준화·중심화는 학습분만 사용")
    S.to_csv(cache, index=False)
S = pd.read_csv(cache)

def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    return ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))
def pair(g, col, strata=("task", "k")):
    num = den = 0.0
    for _, h in g.groupby(list(strata)):
        p, n = h[h.y == 1][col].values, h[h.y == 0][col].values
        if len(p) and len(n): num += auc(p, n) * len(p) * len(n); den += len(p) * len(n)
    return (num / den if den else np.nan), int(den)
def boot(g, cols, strata, B=200):
    g = g.assign(eid=g.task + "#" + g.init.astype(str)); idx = {e: h for e, h in g.groupby("eid")}
    grp = g.drop_duplicates("eid").groupby(["task", "y"]).eid.apply(list); bs = []
    for _ in range(B):
        b = pd.concat([idx[e] for ids in grp for e in rng.choice(ids, len(ids))]); bs.append([pair(b, c, strata)[0] for c in cols])
    bs = np.array(bs, float); return np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0), bs
def nfs(g): return f"{g[g.y==1].drop_duplicates(['task','init']).shape[0]}/{g[g.y==0].drop_duplicates(['task','init']).shape[0]}"

S["phys_open"] = S.opening; S["phys_tilt"] = S.tilt; S["phys_slip"] = S.slip; S["clock"] = S.k.astype(float); S["grasp_t"] = S.grasp_t
COLS = ["Ours", "H_raw_all", "H_center_all", "H_raw_slip", "H_center_slip", "H_raw_place", "H_center_place", "phys_open", "phys_tilt", "phys_slip", "grasp_t"]
NM = dict(Ours="기존 Ours", H_raw_all="파지후 헤드", H_center_all="파지후 헤드(칸 중심화)", H_raw_slip="빠짐 전용", H_center_slip="빠짐 전용(중심화)", H_raw_place="잘못놓음 전용",
          H_center_place="잘못놓음 전용(중심화)", phys_open="[진단] 그리퍼 벌어짐", phys_tilt="[진단] 물체 기울기", phys_slip="[진단] 손-물체 상대위치 변화", grasp_t="파지 시각", clock="호출 번호")

def block(title, g0, strata, extra=()):
    cols = COLS + list(extra); rows = []
    sets = (("놓침 전체", g0.y >= 0), ("빠짐", (g0.y == 0) | (g0.kind == "slip")), ("잘못놓음", (g0.y == 0) | (g0.kind == "place")))
    out = {NM[c]: {} for c in cols}; base = {}
    for lab, m in sets:
        g = g0[m]; lo, hi, bs = boot(g, cols, strata)
        for j, c in enumerate(cols):
            a = pair(g, c, strata)[0]; out[NM[c]][f"{lab} ({nfs(g)})"] = f"{a:.3f} [{lo[j]:.2f},{hi[j]:.2f}]"
            if c.startswith("H_"):
                dlt = bs[:, j] - bs[:, 0]; out[NM[c]][f"{lab}: Ours 대비"] = f"{a - pair(g, 'Ours', strata)[0]:+.3f} [{np.nanpercentile(dlt,2.5):+.2f},{np.nanpercentile(dlt,97.5):+.2f}]"
    r = pd.DataFrame(out).T; print(f"\n===== {title} ====="); print(r.fillna("").to_string()); return r

A = S[(S.y == 0) | (S.rem >= 20)]
r1 = block("[주 지표] 같은 과제·같은 호출 번호 쌍, 둘 다 잡고 있음, 실패는 놓침까지 20스텝 이상 (파지 후 전 구간)", A, ("task", "k")); r1.to_csv(OUT / "post_main_samecall.csv")
r2 = block("[참고] 같은 과제 쌍, 파지 후 11~20스텝 시점 정렬, 놓침까지 20스텝 이상 (호출 번호는 안 맞춤 -> '호출 번호' 기준선 포함)", A[A.d == 20], ("task",), ("clock",)); r2.to_csv(OUT / "post_aligned20.csv")
r3 = block("[참고] 같은 과제·같은 호출 번호 쌍, 놓침까지 남은 스텝 제한 없음", S, ("task", "k")); r3.to_csv(OUT / "post_samecall_allrem.csv")

print("\n===== [과제별] 같은 호출 번호 쌍, 놓침까지 >=20. 실패/성공 에피소드 각 5개 이상만 CI, 그 밖은 '참고' =====")
rows = []
for t, g in A.groupby("task"):
    nf, ns = g[g.y == 1].drop_duplicates("init").shape[0], g[g.y == 0].drop_duplicates("init").shape[0]; row = dict(task=t.replace("libero_", ""), 실패=nf, 성공=ns, 빠짐=g[g.kind == "slip"].init.nunique(), 잘못놓음=g[g.kind == "place"].init.nunique(), 쌍=pair(g, "Ours")[1])
    if row["쌍"] < 10 or min(nf, ns) < 3: rows.append(row); continue
    cols = ["Ours", "H_raw_all", "H_center_all", "phys_open"]
    if min(nf, ns) >= 5:
        lo, hi, _ = boot(g, cols, ("task", "k"), 200)
        for j, c in enumerate(cols): row[NM[c]] = f"{pair(g, c)[0]:.2f} [{lo[j]:.2f},{hi[j]:.2f}]"
    else:
        for c in cols: row[NM[c]] = f"{pair(g, c)[0]:.2f} (참고)"
    rows.append(row)
r = pd.DataFrame(rows).fillna("—"); print(r.to_string(index=False)); r.to_csv(OUT / "post_pertask.csv", index=False)
ok = [x for x in rows if "기존 Ours" in x and "참고" not in x["기존 Ours"]]
print(f"\nCI 를 낸 과제 {len(ok)}개 중 파지후 헤드 > Ours: {sum(float(x['파지후 헤드'][:4]) > float(x['기존 Ours'][:4]) for x in ok)}, 중심화 헤드 > Ours: {sum(float(x['파지후 헤드(칸 중심화)'][:4]) > float(x['기존 Ours'][:4]) for x in ok)}")
