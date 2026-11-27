"""기존 Ours 가 같은 상태의 후보 Action 들에 서로 다른 위험 점수를 주는지, 성공 후보를 더 낮게 보는지 확인. 출력 results_candscore/.
- Ours = suf_mean(행동 전문가 suffix 은닉상태를 denoise 10스텝 x 50위치 평균, 1024) -> 학습분 표준화 -> Linear(1024,1) (verify_predict2.py).
  suffix 은닉상태는 denoise 중 x_t 에 따라 계산되므로 같은 관측이라도 노이즈(후보)마다 다르다.
- LOTO 헤드 가중치는 저장돼 있지 않다 -> verify_predict2.py 와 같은 데이터·순서·설정(PI.fit_linear wd 1.0 seed 0)으로 다시 맞추고,
  기존 loto1000_scores.csv 를 재현하는지 확인한 뒤에만 쓴다(새 모델이 아니라 기존 모델 재구성).
- 상태: results_pilot3 의 유효 20개. 같은 시드로 발동 호출까지 재생(정책 행동 = 저장 행동 확인), 그 관측에서 후보 4개를 pilot 과 같은 시드로 만들며 suf_mean 기록.
  환경 분기·롤아웃은 하지 않는다(결과는 pilot3 기록 사용).
"""
import os, sys, json
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
for p in (HERE, Path.home() / "yuna/_ext/safe_official", ROOT / "xattn_detector", ROOT / "safe_detector", ROOT / "reward_guidance"): sys.path.insert(0, str(p))
import pilot_bon as PB
import pre_improve as PI
from fasi.envs.libero_env import LiberoTask
from token_tap import TokenTap
from vla_setup import make_vla
OUT = HERE / "results_candscore"; dev = "cuda"

# ---- 1. 기존 LOTO 헤드 재구성 (verify_predict2.py 와 같은 적재 순서)
eps = []
for src in ("stage2_A", "stage3_A"):
    for l in (HERE / "data" / src / "episodes.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l); eps.append(dict(task=f"{r['suite']}/t{r['task']}", init=r["init"], fail=int(not r["success"]), x=np.load(HERE / "data" / src / r["npz"])["suf_mean"].astype(np.float32)))
LO = pd.read_csv(HERE / "results_diag/loto1000_scores.csv")
R = [json.loads(l) for l in (HERE / "results_pilot3/pilot_results.jsonl").read_text().splitlines()]; V = [r for r in R if r["status"] == "평가"]
heads = {}
for t in sorted({r["task"] for r in V}):
    tr = [e for e in eps if e["task"] != t]; te = [e for e in eps if e["task"] == t]
    A = np.concatenate([e["x"] for e in tr]); mu, sd = A.mean(0), A.std(0) + 1e-6
    y = np.concatenate([np.full(len(e["x"]), float(e["fail"]), np.float32) for e in tr])
    net = PI.fit_linear((A - mu) / sd, y, np.ones(len(A), np.float32), 1.0, 0, dev)
    with torch.no_grad(): s = np.concatenate([net(torch.from_numpy((e["x"] - mu) / sd).to(dev))[:, 0].cpu().numpy() for e in te])
    ref = LO[LO.task == t].sort_values(["init", "k"]); mine = pd.DataFrame([(e["init"], k) for e in te for k in range(len(e["x"]))], columns=["init", "k"]).assign(s=s).sort_values(["init", "k"])
    d = float(np.abs(mine.s.values - ref.score.values).max()); heads[t] = (net, mu, sd); print(f"[헤드 재구성] {t}: 기존 LOTO 점수와 최대 차 {d:.2e}", flush=True)
    assert d < 1e-3, "기존 점수 재현 실패"

# ---- 2. 후보별 suf_mean 과 점수
vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None; rows = []
def gen(task, seed):
    ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
    b = vla.batch_for(ag, wr, task.state8(), task.language); tap.reset()
    env, _ = vla.denoise(b, torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)), [], None, return_norm=True)
    pv = tap.pop(want_steps=("all",))["suf_all"].float().cpu().numpy(); return env[0], pv.mean(axis=(0, 1)).astype(np.float32)
for r in V:
    suite, tid = r["task"].split("/")[0], int(r["task"].split("/t")[1]); init, kt = r["init"], r["k_trig"]
    src = "stage2_A" if (HERE / "data/stage2_A" / f"{suite}_t{tid}_i{init}.npz").exists() and any(e["task"] == r["task"] and e["init"] == init for e in eps[:360]) else "stage3_A"
    z = np.load(HERE / "data" / src / f"{suite}_t{tid}_i{init}.npz")
    if cur != (suite, tid):
        if task is not None: task.close()
        task = LiberoTask(suite, tid); cur = (suite, tid)
    task.reset(init); t = 0; ad = 0.0
    for k in range(kt):
        a, _ = gen(task, 1000 * tid + 17 * init + t); ad = max(ad, float(np.abs(a - z["actions"][k]).max()))
        for j in range(10): task.step(a[j]); t += 1
    net, mu, sd = heads[r["task"]]; C = [gen(task, 1000 * tid + 17 * init + t + PB.OFF * s) for s in range(4)]
    X = np.stack([c[1] for c in C])
    with torch.no_grad(): sc = net(torch.from_numpy((X - mu) / sd).to(dev))[:, 0].cpu().numpy()
    X10 = np.stack([c[0][:10, :6].ravel() for c in C]); pl2 = [float(np.linalg.norm(X10[a_] - X10[b_])) for a_ in range(4) for b_ in range(a_ + 1, 4)]
    chk = dict(replay_act_dev=ad, cand0_vs_stored_suf=float(np.abs(X[0] - z["suf_mean"][kt]).max()), cand0_score_vs_stored=float(abs(sc[0] - LO[(LO.task == r["task"]) & (LO.init == init) & (LO.k == kt)].score.iloc[0])),
               L2_matches_pilot=float(np.abs(np.array(pl2) - np.array(r["pair_L2_first10"])).max()), suf_pair_L2=[float(np.linalg.norm((X[a_] - X[b_]) / sd)) for a_ in range(4) for b_ in range(a_ + 1, 4)])
    for s in range(4):
        rows.append(dict(i=r["i"], task=r["task"], init=init, cand=s, score=float(sc[s]), res_i=r["results"][f"{s}i"], res_ii=r["results"][f"{s}ii"] if s else r["results"]["0i"], **(chk if s == 0 else {})))
    print(f"[{r['i']}] {r['task']} i{init}: 점검 재생행동 {ad:.1e}, 후보0 suf 차 {chk['cand0_vs_stored_suf']:.1e}, 후보0 점수 차 {chk['cand0_score_vs_stored']:.1e}, 행동 L2 일치 {chk['L2_matches_pilot']:.1e} | 점수 {np.round(sc, 3)} | i {[r['results'][f'{s}i'] for s in range(4)]}", flush=True)
pd.DataFrame(rows).to_csv(OUT / "candidate_scores.csv", index=False)
if task is not None: task.close()
tap.close()
