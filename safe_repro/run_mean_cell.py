"""참고용 Mean/Mean 칸. 공식 pi0 스윕에는 없는 설정이므로 `grid_mean.jsonl` 에 따로 쓴다.

공식 `submit_pi0diff_libero.bash` 는 horizon/diff 를 {0.0, 1.0, concat-2} 로만 돈다. Mean 은
`PizeroDatasetConfig` 의 dataclass 기본값일 뿐 pi0 실험에서 쓰이지 않는다. 그런데 Head T 가 쓰는
`suf_mean` 이 정확히 Mean/Mean 이라서, 같은 특징 위에서 SAFE 탐지기와 Head T 를 맞붙이려면 이 칸이
필요하다. 공식 9칸 표(`grid.jsonl`)와 섞이지 않게 파일을 나눈다.
"""
import itertools, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wandb; wandb.init(mode="disabled")
import rollouts2 as R2, run as RUN, run2 as RUN2

rs, id2g = R2.load_rollouts(RUN2.DATA_A, "Mean", "Mean")
out = Path(__file__).resolve().parent / "results2/grid_mean.jsonl"
for model, lr, reg, seed in itertools.product(("indep", "lstm"), RUN.LRS, RUN.REGS, RUN.SEEDS):
    t0 = time.time()
    _, splits, _, lg, _ = RUN.run_once(rs, id2g, model, lr, reg, seed, 1000, "cuda")
    row = dict(agg_hori="Mean", agg_diff="Mean", model=model, lr=lr, reg=reg, seed=seed,
               early_seen=RUN.headline(lg, "val_seen")[0], end_seen=RUN.headline(lg, "val_seen")[1],
               early_unseen=RUN.headline(lg, "val_unseen")[0], end_unseen=RUN.headline(lg, "val_unseen")[1],
               early_seen_task=lg.get("falert_early_roc_auc_taskwise/model_val_seen"),
               early_unseen_task=lg.get("falert_early_roc_auc_taskwise/model_val_unseen"),
               end_unseen_task=lg.get("falert_end_roc_auc_taskwise/model_val_unseen"),
               sec=time.time() - t0)
    with open(out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
print("끝", out)
