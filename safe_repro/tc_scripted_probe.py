"""스크립트 파지 후보 성공률 시험: v2 에서 후보 8개가 전부 실패한 상태 중 N 개. 분기 상태(저장 행동 재생) -> 스크립트 서보(최대 120스텝, 물체를 들면 종료)
-> 이후 π0.5(시드 규칙, 10스텝마다) -> tc_collect 와 같은 종료·judge2 판정. 출력 results_tc_mixcand/probe.jsonl"""
import argparse, json, time
import numpy as np, pandas as pd, torch
import tc_collect as TC
from tc_collect import HERE, P2, LiberoTask, StateLogger, TokenTap, make_vla
import tc_scripted as SC
OUT = HERE / "results_tc_mixcand"; OUT.mkdir(exist_ok=True)

def run_scripted(task, vla, tap, tid, init, t0, max_script=120):
    sc = SC.Scripted2(task); log = StateLogger(task); g, acts, t, ok = [], [], t0, False
    if not sc.ok: return dict(result="스크립트 없음", acts=[], n_script=0)
    for _ in range(max_script):
        a, ph = sc.action(); task.step(a); acts.append(a); g.append(float(a[6])); t += 1; log.record(t)
        if task.success(): ok = True; break
        if sc.done(): break
    n_script = len(acts); reason = "success" if ok else None
    while not ok and t < task.max_steps:
        fa = P2.first_anchor(g)
        if fa is not None and t - (t0 + fa) >= 66: break
        if fa is None and t - t0 >= P2.W_CLOSE: break
        a = __import__("pilot_bon").policy(vla, tap, task, 1000 * tid + 17 * init + t)
        for j in range(10):
            task.step(a[j]); g.append(float(a[j][6])); t += 1; log.record(t)
            if task.success(): ok = True; break
    p = log.pack(); T = p["obj_touch"]; Hh = T & ~p["obj_support"]; res, tc = P2.judge2(np.array(g), T, Hh)
    if ok and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
    return dict(result=res, acts=np.array(acts), n_script=n_script, t_close=None if tc is None else t0 + tc, success_end=ok, obj=sc.g["obj"])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20); args = ap.parse_args()
    S = TC.build_pool(); V2 = [json.loads(l) for l in (HERE / "results_tc_v2/full_e25/states.jsonl").read_text().splitlines() if l.strip()]
    allfail = [r for r in V2 if not any(x.startswith("정상파지") for x in r["result"])]; rng = np.random.default_rng(0); pick = [allfail[i] for i in sorted(rng.choice(len(allfail), args.n, replace=False))]
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); task = None; cur = None; out = []
    for r in pick:
        o = r["order"]; p = S.iloc[o]; suite, tid = p.task.split("/")[0], int(p.task.split("/t")[1]); init, kt = int(p.init), int(p.k)
        st = np.load(HERE / "data" / p.src / f"{suite}_t{tid}_i{init}.npz")["actions"]
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        task.reset(init)
        for k in range(kt):
            for j in range(10): task.step(st[k, j])
        t0 = time.time(); res = run_scripted(task, vla, tap, tid, init, 10 * kt)
        rec = dict(order=o, task=p.task, trigger=bool(p.trigger), v2_results=r["result"], result=res["result"], n_script=res["n_script"], obj=res.get("obj"), success_end=res.get("success_end"), sec=round(time.time() - t0, 1))
        out.append(rec); open(OUT / "probe.jsonl", "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[o{o}] {p.task} 대상 {rec['obj']} | 스크립트 {rec['n_script']}스텝 -> {rec['result']} | v2 후보: {sorted(set(r['result']))}", flush=True)
    if task is not None: task.close()
    y = [x["result"].startswith("정상파지") for x in out]; print(f"\n스크립트 파지 첫 파지 성공 {sum(y)}/{len(y)}")

if __name__ == "__main__":
    main()
