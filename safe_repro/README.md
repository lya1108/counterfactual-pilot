# SAFE 재현 — 1단계 (denoising 축 Mean 고정 예비 재현)

[SAFE: Multitask Failure Detection for Vision-Language-Action Models](https://arxiv.org/abs/2506.09937)
(NeurIPS 2025) 의 탐지기를 **공식 구현 그대로** 우리 π0.5 / LIBERO 롤아웃에 적용한다.

공식 코드는 `~/yuna/_ext/safe_official` (`github.com/vla-safe/SAFE`), 특징 추출 지점 확인용으로
`~/yuna/_ext/openpi_safe` (`github.com/vla-safe/openpi`) 를 받아 두었다. 둘 다 git 추적 제외.

## 무엇이 공식이고 무엇이 우리 것인가

| | 출처 |
|---|---|
| SAFE-MLP (`IndepModel`), SAFE-LSTM (`LstmModel`), 손실, 학습 루프, L2 항, optimizer | **공식, 수정 없음** |
| `RolloutDataset` (패딩·역빈도 클래스 가중), `split_rollouts_by_seen_unseen` (60/40) | **공식, 수정 없음** |
| `eval_scores_roc_prc` (falert_early / falert_end), `eval_functional_conformal` | **공식, 수정 없음** |
| `rollouts.py` (우리 npz → `Rollout`), 4그룹 고정 홀드아웃, `run.py`, `analyze.py` | 우리 것 |
| `clock` 대조군, Head T 이식 | 우리 것 (공식에 없음) |

유일한 공식 코드 수정은 `safe_official_py312.patch` 1줄 — `Config.train` 의 mutable dataclass
기본값이 Python 3.12 에서 거부된다 (SAFE 는 3.10 대상). 수치에 영향 없다.

## 특징이 같다는 근거

`vla-safe/openpi` 의 `src/openpi/models/pi0.py:334-337`:

```python
cur_feat = suffix_out[:, -self.action_horizon:]   # 기록되는 것
v_t = self.action_out_proj(cur_feat)              # 투영은 그 다음
```

저장 shape 는 `pre_velocity (10, 50, 1024)` = (denoise 스텝, action horizon, dim) 이고
(`failure_prob/data/pizero.py:33`), 우리 `token_tap` 은 같은 텐서를 같은 슬라이스로 잡는다.
**측정으로 확인: `agg_hori="Mean"` 으로 만든 특징이 우리 `suf_mean` 과 최대 절대차 9.3e-10.**

### 이탈 (명시)

1. **`agg_diff` 가 Mean 에 고정돼 있다.** 우리 `suf_tokens` 는 수집 시점에 denoise 축이 이미 평균됐다.
   논문의 π0 격자(Table 10)는 `agg_diff ∈ {First, Last, First&Last}` 를 쓸고 **Mean 을 쓰지 않는다.**
   이 축을 열려면 호출당 (10,50,1024) 을 저장하는 재수집이 필요하다 (GPU 약 2시간, 10 GB).
2. **unseen 비율이 4/20 = 20%** 다 (논문 30%). 이 프로젝트의 고정 홀드아웃을 유지하기 위한 것.
3. 우리 설정은 π0.5 · 4개 suite 20 task · 결정적 단일 샘플, 논문은 π0 · LIBERO-10 10 task ·
   `temp0.5-sample10`. train 96 / val_seen 64 / val_unseen 200 (논문 210/140/150).

## 결과

### 1단계 (단일 seed, `results/`)

격자 360 칸 = agg_hori 4 × lr 5 × λ_reg 3 × seed 3 × 모델 2. 평균 2.0초/칸, GPU 283 MiB.
**이 디렉터리의 표는 seed 0 하나**다. 3 seed 표는 아래 `results3/` 를 볼 것.

### 1b단계 (공식 베이스라인 포함, 3 seed, `results3/`)

베이스라인 격자 396 칸 = (embed 32 설정 + logpZO 1) × agg_hori 4 × seed 3, 실패 0칸.
설정은 `scripts/batch_training/submit_pi0diff_libero.bash` 그대로:
cosine/euclid `topk ∈ {1,5,10}` × `cumsum ∈ {F,T}`, mahala `cumsum ∈ {F,T}`,
pca_kmeans `pca_dim ∈ {32,64,128}` × `n_clusters ∈ {16,32,64}` × `cumsum ∈ {F,T}`,
logpZO `batch_size=32, forward_chunk_size=512`.

**`rnd` 는 뺐다** — `batch["action_vectors"]`(예측 행동 청크)를 우리가 저장하지 않았다.
**행동 분산 계열(total/pos/rot/gripper var, stac_mmd, entropy_linkage)도 뺐다** — 호출당 행동 샘플이
여러 개여야 하는데 우리는 하나다. 둘 다 2단계 재수집으로만 닫힌다 ([STAGE2.md](STAGE2.md)).

선택은 **`val_seen` 의 pooled `falert_early` seed 평균 argmax**. `val_unseen` 은 선택에 쓰지 않았다.

| 탐지기 | early pooled | **early task-macro** | end pooled | end task-macro |
|---|---|---|---|---|
| SAFE-MLP | 0.346±0.039 | 0.648±0.041 | 0.900±0.050 | 0.958±0.028 |
| SAFE-LSTM | 0.389±0.052 | **0.698±0.032** | 0.768±0.082 | 0.845±0.056 |
| embed-mahala | 0.281±0.006 | 0.652±0.009 | **0.993±0.003** | **0.989±0.004** |
| embed-cosine | 0.363±0.066 | 0.615±0.006 | 0.814±0.053 | 0.854±0.033 |
| embed-euclid | 0.413±0.151 | 0.542±0.041 | 0.863±0.040 | 0.859±0.048 |
| embed-pca_kmeans | 0.377±0.056 | 0.439±0.035 | 0.655±0.048 | 0.656±0.014 |
| logpZO | **0.501±0.080** | 0.308±0.110 | 0.705±0.102 | 0.470±0.228 |
| **Head T (우리 선형 헤드)** | 0.618±0.026 | **0.722±0.021** | 0.840±0.022 | 0.877±0.032 |
| **clock (시계만)** | 0.235±0.000 | **0.500±0.000** | 0.981±0.000 | 0.968±0.000 |

`val_unseen` 은 seed 와 무관하게 **항상 같은 200 롤아웃**(고정 홀드아웃 4그룹)이다. seed 가 움직이는 것은
train/val_seen 재추출과 모델 초기화뿐이고, 그래서 `clock` 의 표준편차가 정확히 0 이다.

#### 읽는 법

**pooled 로 줄 세우면 정반대 결론이 나온다.** logpZO 는 pooled 1등(0.501)이면서 task-macro 꼴찌(0.308)다.
홀드아웃 네 과제의 실패율이 42/50, 11/50, 11/50, 36/50 로 크게 달라 과제 간 점수 오프셋이 pooled 를
지배한다. **task-macro 가 읽어야 할 수치다.**

**`falert_end` 는 길이를 재고 있다.** `clock` 이 0.981/0.968 이고, embed-mahala 는 그보다도 높은
0.993/0.989 다 — 전체 길이 기준으로 보면 mahala 는 사실상 진행도 측정기다. 같은 mahala 의
`falert_early` 는 0.281 로 뒤에서 둘째다. 공식 대표 지표가 `falert_early` 인 이유가 여기서 보인다.

**공식 방법 중에서는 SAFE-LSTM 이 가장 낫다** (task-macro 0.698). 논문이 "SAFE 가 최고이거나 동급"이라고
한 주장과 방향이 맞는다. 다만 우리 Head T(0.722)가 그보다 높다 — 차이는 특징이 아니라 탐지기다
(Head T 는 특징 표준화 + 가중 BCE 선형, SAFE 는 `normalize_hidden_states=False` 가 기본).

#### seed 는 무엇을 바꾸는가

SAFE 는 분할과 모델 생성 앞에서 `seed_everything(seed)` 를 **한 번만** 부르므로 한 seed 가 둘 다 움직인다.
`run_once(..., split_seed=...)` 로 분해했다 (SAFE-LSTM, 선택된 설정, val_unseen pooled):

| | 값 | 표준편차 |
|---|---|---|
| 공식 (분할+초기화 함께) | 0.449 / 0.358 / 0.360 | 0.0518 |
| 분할 고정, 초기화만 | 0.459 / 0.422 / 0.476 | 0.0280 |
| 초기화 고정, 분할만 | 0.459 / 0.380 / 0.368 | 0.0495 |

**분할이 지배적이다.** seed 변동의 대부분은 train/val_seen 을 어떻게 나누느냐에서 온다 — 학습셋이
96 롤아웃뿐이기 때문이다. 2단계에서 과제당 롤아웃을 균등하게 늘리면 줄어들 변동이다.

## 재현

```bash
conda activate fasi
python safe_repro/run.py --smoke            # 배선 확인
python safe_repro/run.py --grid             # 360 칸, GPU 약 15분
python safe_repro/analyze.py                # 선택·CP·비교표
```


## 2단계 (`results2/`) — 공식 9칸, SAFE-MLP/LSTM 만

데이터는 `data/stage2_A` (360 ep, 호출마다 `pre_velocity` (10,50,1024) 원본). 범위 축소와 수집
재현성, 선택 규칙 문제는 `STAGE2.md` 아래쪽에 적었다.

Task Failure AUROC (val_unseen, 3 seed):

| 탐지기 | 집계칸 | early pooled | early task-macro | end pooled | end task-macro |
|---|---|---|---|---|---|
| SAFE-MLP | Last/Last | 0.313±0.012 | 0.658±0.077 | 0.930±0.023 | 0.949±0.036 |
| SAFE-LSTM | Last/Last | 0.449±0.084 | 0.637±0.058 | 0.787±0.088 | 0.872±0.031 |
| SAFE-MLP (Mean/Mean) | Mean/Mean | 0.511±0.180 | 0.679±0.043 | 0.964±0.023 | 0.957±0.027 |
| SAFE-LSTM (Mean/Mean) | Mean/Mean | 0.463±0.077 | 0.696±0.030 | 0.815±0.019 | 0.811±0.047 |
| **Head T (suf_mean)** | Mean/Mean | **0.735±0.079** | **0.783±0.023** | 0.920±0.033 | 0.913±0.022 |
| Head T (같은 칸) | Last/Last | 0.528±0.119 | 0.623±0.035 | 0.822±0.129 | 0.801±0.071 |
| clock (시계) | — | 0.235±0.000 | 0.500±0.000 | 0.985±0.000 | 0.975±0.000 |

오경보율 5% 작동점(임계값은 val_seen 성공 에피소드에서만):

| 탐지기 | 실제 오경보율 | 실패 탐지율 | 평균 리드타임 |
|---|---|---|---|
| SAFE-MLP | 0.010 | 0.299 | 29 스텝 |
| SAFE-LSTM | 0.091 | 0.440 | 95 스텝 |
| SAFE-MLP (Mean/Mean) | 0.010 | 0.474 | 33 스텝 |
| SAFE-LSTM (Mean/Mean) | 0.003 | 0.306 | 83 스텝 |
| **Head T (suf_mean)** | 0.013 | **0.498** | **134 스텝** |
| clock (시계) | 0.016 | 0.333 | 17 스텝 |
