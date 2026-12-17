# MolmoAct2-LIBERO Backbone Distillation (ViT / LLM 압축) — 실험 기록

대상: `allenai/MolmoAct2-LIBERO` (5.44B VLA)의 backbone(Vision Encoder + LLM)을 압축해 IQ-9075(Hexagon v73) 온디바이스 추론을 가속
학습 서버: NVIDIA H200 (143GB) · 작성일: 2026-07-01 · 모든 success 수치는 LIBERO 시뮬레이션 실측(seed=1000, 4-suite × 5 ep/task = 200 ep)

---

## 0. TL;DR

> **이 실험의 목적**: LIBERO 점수 최대화가 아니라, **MolmoAct2를 사내 데이터로 파인튜닝할 때 어떤 백본 압축 방식이 적합한지에 대한 근거(justification) 확보**. LIBERO는 방법론 검증용 PoC.

- **결론 (핵심)**: **depth pruning + warm-start + fine-tune("자르고 재학습")이 정답. LLM을 작은 모델로 교체(swap)하는 것은 부적합.**
  - depth-prune은 teacher의 학습된 가중치(특히 **비전-언어 정렬**)를 상속 → 소량 데이터 FT로 회복 O.
  - swap은 정렬을 재초기화 → 대규모 재정렬 데이터 없이는 회복 불가 (LIBERO 8k step FT에도 **5%** 붕괴).
- **방법**: 엄밀히는 KD(teacher 출력 모방)가 아니라 **구조적 depth pruning(layer pruning) + warm-start(가중치 상속) + LIBERO fine-tune**. teacher는 loss에 없고 **가중치 초기화(상속)만** 담당하며, 학습은 학생이 정답 action 라벨로 수행.
- **방식별 성적 (한눈에)**: teacher 99% → ViT절반 **94.5%** → LLM 24층 85% → LLM 18층 39.5% → **LLM swap(Qwen3-1.7B) 5%** ❌
- **ViT 압축 성공**: Vision Encoder를 **25층 → 12층(절반)** 으로 줄이고 LIBERO success **94.5%** 달성 (teacher 99% 대비 −4.5%p). 온디바이스 ViT latency **~1103ms → ~552ms (≈2×)** 예상.
- **핵심 교훈**: **teacher 임베딩만 맞추는 KD(embed-KD)는 불충분**(48.5%)했고, **실제 task(LIBERO action label) fine-tune이 결정적**(94.5%)이었다.
- **LLM 압축**: 24층(÷1.5)까지는 회복 가능(85%), 18층(÷2)은 붕괴(39.5%) — 이후 사내 VTP(LLM→33%/AE→61%)가 이 축을 대체하여 **ViT 집중으로 전환**.
- **최종 ViT Pareto**: **10L 96.0%@~440ms(정확도 우선)** / **8L+FFN40% 94.0%@~268ms(효율 우선, 4.1×)** — 상세 §4.1.4.
- **LLM student 후보로 검토된 VibeThinker-1.5B는 부적합**으로 판단(아래 §5).

### 핵심 지표 (LIBERO 4-suite, 200 ep)

| 모델                                   | Spatial | Object | Goal   | Long   | **전체**     | 파라미터 | ViT 온디바이스(추정)  |
| -------------------------------------- | ------- | ------ | ------ | ------ | ------------ | -------- | --------------------- |
| Teacher (ViT 25L, LLM 36L)             | 98      | 100    | 100    | 98     | **99.0%**    | 5.44B    | ~1103 ms              |
| ViT 12L, embed-KD only                 | 48      | 62     | 60     | 24     | 48.5%        | 5.24B    | ~552 ms               |
| ViT 16L, embed-KD only                 | 60      | 98     | 82     | 64     | 76.0%        | 5.32B    | ~672 ms               |
| ViT 12L + LIBERO FT (2k step)          | 92      | 96     | 92     | 74     | 88.5%        | 5.24B    | ~552 ms               |
| **ViT 12L + LIBERO FT (5k step)**      | **98**  | **98** | **96** | **86** | **94.5%**    | 5.24B    | **~552 ms**           |
| 결합: ViT12 + **LLM 24L**(÷1.5) + AE24 | 92      | 94     | 82     | 72     | **85.0%**    | 3.84B    | ~552 ms + LLM ~276 ms |
| 결합: ViT12 + **LLM 18L**(÷2) + AE18   | 66      | 32     | 38     | 22     | **39.5%** ❌ | 3.14B    | ~552 ms + LLM ~207 ms |

---

## 1. 배경 & 목표

- MolmoAct2-LIBERO는 Molmo2-ER(=Qwen3-4B 기반 VLM) + flow-matching action expert 구조의 VLA.
- 온디바이스(IQ-9075/Hexagon v73)에서 **Vision Encoder + LLM 추론 지연이 큼** → backbone을 압축해 가속하는 것이 목표.
- 최종 목표는 **5–10 fps** (현재 온디바이스 파이프라인 ~2.21s = ~0.45fps, 별도 VisionTokenPrune 적용 기준). 본 문서는 그 첫 단계인 **backbone(ViT·LLM) 구조 압축 + distillation**을 다룬다.

### 대상 모델 구조 (teacher, config.json 실측)

| 컴포넌트                            | 사양                                                                                                           | 파라미터                    |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------- | --------------------------- |
| Vision Encoder (SigLIP-so400m 계열) | hidden 1152, **25층 실행**(27 선언, connector tap -3), 16 heads, patch14, 378px, conv 없음(patch embed=Linear) | 0.439B                      |
| LLM (Qwen3-4B 구조)                 | hidden 2560, **36층**, 32 Q / 8 KV(GQA), head_dim 128, qk-norm(qwen3), vocab 154624                            | ~4.43B (embed+lm_head 포함) |
| Action Expert (flow-matching)       | hidden 768, **36블록**(LLM 층당 1개, per-layer KV 조건화), 10-step Euler                                       | 0.578B                      |

---

## 2. 온디바이스 병목 (요약, 상세는 별도 QNN 문서 참조)

- 별도 온디바이스 프로파일(IQ-9075) 기준: 전체 파이프라인 ~3.68s 중 **Vision Encoder가 최대 단일 컴포넌트(~1103ms, ~30%)**, 층당 ~42ms 균일, MatMul-bound(attn×V가 VTCM 스필로 비효율).
- 별도 최적화 VisionTokenPrune(무학습)으로 3.68s → 2.21s(~1.67×) 달성했으나, **이는 ViT _이후_ 토큰을 잘라 LLM/action만 가속하고 Vision Encoder 자체는 못 줄임** → 남은 최대 병목은 여전히 Vision Encoder.
- 따라서 **Vision Encoder 자체를 줄이는 것(depth/token)** 이 distillation의 1순위, 그다음 LLM.

---

## 3. 방법: Compress-then-Finetune

teacher 출력을 loss로 모방하는 고전 KD 대신, **가중치 상속 + task 재학습** 3단계:

1. **구조적 depth pruning** — teacher의 레이어를 균등 격자(strided)로 부분 선택
   - ViT: 25층 → 12층
   - LLM: 36층 → 18층, **action expert도 동일 stride로 18블록** (per-layer KV 결합이 층별 정렬돼야 함)
   - connector tap은 `vit_layers=[-1,-4]`로 재설정(축소 깊이에서 전 층이 실행되도록)
2. **warm-start** — 선택된 teacher 레이어의 **실제 가중치로 초기화** (랜덤 아님), 변경 없는 부분(embedding·connector·lm_head)은 그대로 복사 → teacher 지식 대부분 보존
3. **compress-then-finetune** — pruning으로 손실된 능력을 **LIBERO 데이터로 fine-tune**(모델 고유 flow-matching action loss = 정답 action 예측)으로 회복

> loss에 teacher가 직접 들어가지 않는다. teacher 지식 전달은 **warm-start(가중치 상속)** 로, 능력 회복은 **task 지도(LIBERO 정답 action)** 로 이뤄진다.

---

## 4. 실험 결과

### 4.1 Vision Encoder 압축 (완료)

- **1차 시도 — embed-KD (teacher 비전 임베딩 매칭)**: student ViT의 connector 출력 임베딩을 teacher와 MSE+cosine으로 맞춤.
  - vision embed cosine 0.16 → **0.96** 까지 학습됐으나, **closed-loop success는 48.5%(12층)/76%(16층)** 로 부적합.
  - 원인: 임베딩을 맞춰도 다운스트림 action 충실도를 보장 못 함(특히 long-horizon 오차 누적).
- **2차 — compress-then-finetune (LIBERO action FT)**: 동일 12층 student를 LIBERO에서 fine-tune.
  - 2k step → 88.5%, **5k step → 94.5%** (long-horizon 24→74→86%).
  - **결론: Vision Encoder를 절반(25→12층)으로 줄이고 success 94.5%(teacher −4.5%p) 달성.**

#### 4.1.1 ViT 레이어 선택 — SNR 기반 pruning (VTP가 LLM/AE만 가속 → ViT가 유일한 남은 병목)

- **동기**: 사내 VTP(Grid-Sampler)+QNN이 LLM(→33%)·AE(→61%) latency를 줄였으나, VTP는 ViT _이후_ 토큰만 자르므로 **ViT 연산은 그대로** → ViT가 유일한 남은 병목.
- **per-layer SNR** = 10·log₁₀(E‖in‖²/E‖out−in‖²): ViT 25층 중 **초기 L0–9 저SNR(크게 변환=중요), 후기 L10–24 고SNR(거의 안 변함=중복)** → SNR-keep12=[0–9,23,24].

| ViT 12층 구성    | embed-KD         | Spatial | Object | Goal   | Long   | **전체**     |
| ---------------- | ---------------- | ------- | ------ | ------ | ------ | ------------ |
| strided          | O                | 98      | 98     | 96     | 86     | 94.5%        |
| SNR keep-set     | ✗(warm-start+FT) | 100     | 60     | 76     | 50     | 71.5%        |
| **SNR keep-set** | **O**            | **100** | **98** | **98** | **86** | **🏆 95.5%** |

- **교훈 1 — embed-KD는 ViT pruning에 필수**: 동일 SNR 선택인데 embed-KD 유무로 71.5%→95.5% (+24%p). (embed cosine 0.96 도달이 회복의 전제)
- **교훈 2 — SNR 선택 유효**: embed-KD를 갖추면 SNR이 strided를 근소 상회(95.5 vs 94.5). per-layer SNR이 "중요 초기층 보존 + 중복 후기층 제거"를 잘 골라냄.

#### 4.1.2 ViT 압축 사다리 (SNR + embed-KD + FT)

| ViT 깊이       | 압축     | Spatial | Object | Goal | Long | **전체**  | ViT 온디바이스(추정) |
| -------------- | -------- | ------- | ------ | ---- | ---- | --------- | -------------------- |
| 25층 (teacher) | 1×       | 98      | 100    | 100  | 98   | 99.0%     | ~1103 ms             |
| 12층           | 2.1×     | 100     | 98     | 98   | 86   | 95.5%     | ~530 ms              |
| **10층** 🏆    | **2.5×** | 100     | 100    | 94   | 90   | **96.0%** | **~440 ms**          |
| 8층            | 3.1×     | 100     | 98     | 96   | 84   | 94.5%     | ~350 ms              |

→ **무릎(knee)은 8층, 최적점은 10층(96.0%)**. 후기 중복층 제거는 10층까지 오히려 정확도를 소폭 올림(정규화 효과 추정).

#### 4.1.3 최신(2024–26) 프루닝 기법 비교 — "healing이 방법 차이를 지배한다"

문헌 검토(EvoPress ICML'25, SLEB ICML'24, MKA EMNLP'24, LLM-Streamline ICLR'25, calibration-matters) 후 대표 기법들을 **동일 healing(embed-KD→cos 0.96+ → full task-FT)** 조건에서 8층 급으로 A/B:

| 방법 (8L-급 동일 연산)                 | 아이디어                              | KD cos | **전체 success** |
| -------------------------------------- | ------------------------------------- | ------ | ---------------- |
| **단순 drop (SNR one-shot)**           | 중복층 제거 + teacher 가중치 상속     | 0.956  | **94.5%** 🏆     |
| 최신 탐색 (SLEB-greedy + EvoPress-evo) | embed-loss로 후보 모델 직접 채점·탐색 | 0.970  | 93.0%            |
| 병합 (mean-merge, MKA/LaCo류)          | 버릴 span을 kept 층에 평균 흡수       | 0.957  | 85.0% ❌         |
| width (FFN 채널 40% 컷, AWQ식 중요도)  | 깊이 유지, 연산만 축소 (10L 기반)     | 0.970  | 93.0%            |

**발견 (문헌에 없는 우리 기여):**

1. **강한 healing이 선택/init 차이를 흡수**: 탐색은 사전 proxy를 36% 개선하고도 최종 이득 0, 병합은 오히려 −9.5%p. 문헌의 극적인 기법 간 격차는 **no-healing 평가의 산물**.
2. **KD cosine은 downstream success를 예측 못함** (0.97이 0.956보다 나쁜 사례 반복).
3. **depth가 width보다 효율적** (이 ViT 기준): 동일 연산 절감에서 depth 10→8은 −1.5%p, width 40%는 −3.0%p. (단 ViT는 compute-bound라 width도 latency엔 유효)
4. **depth+width는 중첩 손실 없이 결합됨**: 8L+FFN40% = **94.0%** — drop-8L 대비 −0.5%p로 연산 23.5% 추가 절감 → 효율 챔피언.
5. **실무 권고: 복잡한 기법보다 단순 drop + 강한 healing(embed-KD+task-FT)에 투자하고, 압축은 depth 우선 → width 보충으로.**

#### 4.1.4 최종 ViT Pareto (배포 선택지)

| 구성               | ViT 파라미터 | 온디바이스(추정) | vs teacher | **success** | 용도               |
| ------------------ | ------------ | ---------------- | ---------- | ----------- | ------------------ |
| teacher 25L        | 439M         | ~1103 ms         | 1×         | 99.0%       | 기준               |
| **10L (SNR+KD)**   | ~210M        | **~440 ms**      | 2.5×       | **96.0%**   | **정확도 우선** ⭐ |
| **8L + FFN 40%컷** | **148M**     | **~268 ms**      | **4.1×**   | **94.0%**   | **효율 우선** ⭐   |

(중간 구성: 12L 95.5%@~530ms, 8L 94.5%@~350ms, width-10L 93.0%@~330ms — Pareto 위 두 점에 지배됨)

### 4.2 LLM + Action Expert 압축 (완료 — VTP로 대체되어 종결)

94.5% ViT student를 base로 **LLM + action expert를 동일 stride로 depth pruning + warm-start** → LIBERO FT(6000 step). 압축 강도별:

| LLM 깊이               | 파라미터 | FT loss | 전체 success | 판정                              |
| ---------------------- | -------- | ------- | ------------ | --------------------------------- |
| 36층(full, ViT만 압축) | 5.24B    | 1.10    | 94.5%        | 기준                              |
| **24층 (÷1.5)**        | 3.84B    | 1.83    | **85.0%**    | 회복 가능(추가 step 시 ~90% 여지) |
| 18층 (÷2)              | 3.14B    | 2.10    | 39.5%        | ❌ 붕괴                           |

- **LLM은 ViT와 달리 압축에 매우 민감**: 24층(1/3 제거)은 −9.5%p로 회복 가능하나, 18층(절반)은 붕괴. LLM이 코어 융합·추론 컴포넌트(파라미터 81%)이기 때문.
- 24층 FT loss(1.83)가 ViT-only(1.10)보다 높아 **step 증량 시 추가 회복 여지** 있음.
- **전략적 함의**: ViT 압축 후 **action expert(~580ms)가 최대 단일 컴포넌트**가 됨. LLM 추가 pruning은 latency 이득이 작고(~138ms) 정확도 비용이 큼 → **fps를 위해서는 flow-step distillation(action 축소)이 LLM 추가 pruning보다 고효율.**

### 4.3 LLM 교체(swap) 실험 — Qwen3-1.7B (부적합 확인)

"더 작은 LLM(1.5~1.7B)"을 원할 때, pruning 대신 **작은 사전학습 LLM으로 백본 교체**가 가능한지 실증.

- **후보 선정**: Qwen3.5/3.6(2026)은 **Gated Delta Networks(linear-attention)** 도입 → 표준 per-layer KV 캐시가 없어 **action expert의 cross-attention KV 조건화가 깨짐 → 부적합.** teacher와 동일 아키텍처인 **Qwen3-1.7B**(표준 GQA+qk-norm, KV 차원 8×128=1024 **teacher와 동일**)를 선택.
- **구현**: 공식 변환(`convert_state_dict_qwen3`)으로 Qwen3-1.7B 가중치를 MolmoAct2 텍스트모델 레이아웃에 remap(att_proj=cat[q,k,v], ff_proj=cat[up,gate] 등). ViT 12L(distilled)·action expert 28블록(teacher strided) warm-start, connector 출력(2560→2048)·로봇 특수토큰 임베딩은 재init. → student **2.73B** (LLM 4.43B→1.7B).
- **결과**: LIBERO FT 8000 step(embedding 포함 학습)에도 final loss 3.19(prune은 1.1~2.1), success **5.0%** (spatial12/object8/goal0/long0) — **붕괴.**
- **원인**: LLM 교체는 **비전-언어 정렬**(connector·특수토큰 임베딩·LLM이 비전 토큰을 읽는 능력)을 재초기화함. 이 정렬은 원래 대규모 사전학습(Molmo2/MolmoAct2 pretraining)으로 얻은 것이라, **LIBERO 규모 FT로는 재구축 불가.**

**→ justification 확정**: pruning은 정렬을 **보존**(warm-start)하지만, swap은 정렬을 **파괴**하고 재정렬엔 대규모 데이터가 필요. **사내 데이터 파인튜닝에서 작고 빠른 모델을 원하면 depth-prune+FT가 정답이며, LLM swap은 (호환 아키텍처라도) 비추천.**

---

## 5. 학습된 교훈 / 의사결정

- **embed-KD 단독은 불충분**: 임베딩 cosine이 높아도(0.96) closed-loop success는 절반(48.5%). → **task-level fine-tune 필수.**
- **압축 강도**: ViT 12층은 embed-KD로는 과했고(48.5%), 16층은 76%. 그러나 **FT를 붙이면 12층도 94.5%** 로 회복 → 최종은 fps 우선의 12층 채택.
- **warm-start source**: 결합 student는 teacher가 아니라 **이미 LIBERO-FT된 94.5% student**에서 warm-start(ViT/connector/embed 그대로 + LLM/action만 strided) → 회복 부담 최소화.
- **LLM student 후보 VibeThinker-1.5B(WeiboAI) 검토 → 부적합**:
  - 베이스가 Qwen2.5-Math-1.5B(경쟁 수학/코딩 특화)로 우리 백본 Qwen3-4B와 아키텍처/토크나이저/차원 불일치(hidden 1536 vs 2560, vocab 151936 vs 154624, qk-norm 없음).
  - 교체 시 warm-start 불가(teacher action 지식 소실) + connector resize + 토크나이저 재정렬 + action expert 재결합 + 사실상 VLA 재학습 필요.
  - 수학 CoT 능력은 로봇 visuomotor와 분포가 다르고, 본 체크포인트는 애초에 추론(depth reasoning)이 꺼져 있어 무의미.
  - → 교체가 필요하면 **Qwen3-1.7B(동일 패밀리)** 가 차선, 그러나 **depth-prune이 검증된 최선.**

---

## 6. 온디바이스 latency 영향 & fps 전망

컴포넌트별 온디바이스 추정(층수 선형; VE 층당 ~42ms):

| 컴포넌트                   | teacher               | ViT12만               | ViT12+LLM24           | ViT12+LLM18           |
| -------------------------- | --------------------- | --------------------- | --------------------- | --------------------- |
| Vision Encoder             | ~1103 ms              | ~552 ms               | ~552 ms               | ~552 ms               |
| LLM                        | ~414 ms               | ~414 ms               | ~276 ms               | ~207 ms               |
| Action Expert(flow)        | ~580 ms               | ~580 ms               | ~580 ms               | ~580 ms               |
| **파이프라인(추정, +VTP)** | **~2.21 s (0.45fps)** | **~1.56 s (0.64fps)** | **~1.42 s (0.71fps)** | **~1.35 s (0.74fps)** |
| **LIBERO success**         | 99%                   | **94.5%**             | 85.0%                 | 39.5% ❌              |

- **핵심**: ViT 압축 후 **action expert(~580ms)가 최대 병목**. LLM 추가 pruning은 latency 이득 대비 정확도 비용이 큼.
- 5–10fps 목표에는 backbone pruning만으론 부족 → 다음 레버는 **① action flow-step distillation(10→2-4 step, ~580ms 대폭↓)**, **② 양자화(fp16 fake-quant→INT8)**, 그리고 필요 시 LLM은 24층 수준까지만 완만히.

---

## 7. 재현 (Reproduction)

### 7.1 환경

- 추론/KD/조립: uv venv `molmoact2/.venv` — torch 2.5.1+cu121, transformers 4.57.6 (원본 trust_remote_code 모델 코드 호환 핀). HF 모델은 이 환경에서 로드.
- 학습(FT)/평가: `molmoact2/lerobot/.venv` (`uv sync --extra libero --extra training`) — torch 2.10+cu128, accelerate, LIBERO(robosuite 1.4/mujoco 3.8). `MUJOCO_GL=egl`.
- 데이터: `allenai/MolmoAct2-LIBERO-Dataset` (34.94GB, LeRobot v3, 이미지가 parquet에 바이트로 내장 → 별도 비디오 디코드 불필요).
- LIBERO 첫 실행 대화형 프롬프트는 `~/.libero/config.yaml` 사전 생성으로 우회.

### 7.2 주요 스크립트 (`./work/`)

| 스크립트                    | 역할                                                   |
| --------------------------- | ------------------------------------------------------ |
| `profile_molmoact2.py`      | 단계별 latency 프로파일링(GPU)                         |
| `kd_train_vit.py`           | ViT embed-KD 학습(standalone, HF 모델)                 |
| `assemble_student.py`       | 학습된 ViT를 완전한 HF 체크포인트로 조립               |
| `build_combined_student.py` | ViT12+LLM18+AE18 결합 student 빌드(strided warm-start) |

### 7.3 학습/평가 명령 예시

```bash
# (1) LLM+ViT 결합 student 빌드
python build_combined_student.py --llm_depth 18 --out student_combined_12_18

# (2) LIBERO fine-tune (lerobot, 단일 GPU)
accelerate launch --num_processes=1 --mixed_precision=bf16 -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=allenai/MolmoAct2-LIBERO-Dataset --dataset.root=<snapshot dir> \
  --dataset.video_backend=pyav --dataset.image_transforms.enable=true \
  --policy.type=molmoact2 --policy.checkpoint_path=student_combined_12_18 \
  --policy.action_mode=both --policy.chunk_size=10 --policy.n_action_steps=10 \
  --policy.control_mode="delta end-effector pose" --policy.num_flow_timesteps=8 \
  --policy.gradient_checkpointing=true --policy.model_dtype=bfloat16 \
  --steps=6000 --batch_size=16 --save_freq=6000   # 단일 저장(디스크 절약)

# (3) LIBERO 평가 (4-suite, 5ep)
lerobot-eval --policy.path=<ft ckpt>/pretrained_model \
  --policy.inference_action_mode=continuous --policy.model_dtype=bfloat16 \
  --env.type=libero --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --env.camera_name_mapping='{"agentview_image":"image","robot0_eye_in_hand_image":"wrist_image"}' \
  --eval.batch_size=1 --eval.n_episodes=5 --seed=1000
```

### 7.4 주의사항 (gotcha)

- **디스크**: lerobot 체크포인트는 optimizer state(~fp32 Adam moments, 모델 크기×8)를 함께 저장 → 대용량. `save_freq=steps`(최종 1회) + 사후 `training_state/` 삭제로 관리.
- HF 다운로드 시 XET CDN 불안정 → `HF_HUB_DISABLE_XET=1` + 재시도 루프.
- `~/.cache/huggingface`가 root 소유일 수 있음 → `HF_HOME`을 프로젝트로 리다이렉트.

---

## 8. 산출물

| 산출물                            | 경로                                                    | 비고                                        |
| --------------------------------- | ------------------------------------------------------- | ------------------------------------------- |
| **ViT 12L student (94.5%)** ⭐    | `ft_vit12_v2/checkpoints/005000/pretrained_model`       | Vision Encoder 절반, deployable — 현재 최선 |
| 결합 ViT12+LLM24 student (85.0%)  | `ft_combined_12_24/checkpoints/006000/pretrained_model` | LLM도 ÷1.5, latency↓ / 정확도 −9.5%p        |
| (참고) LLM swap Qwen3-1.7B (5.0%) | `ft_swap17/checkpoints/008000/pretrained_model`         | 음성 결과 — swap 부적합 근거                |
| (참고) 결합 ViT12+LLM18 (39.5%)   | 삭제됨                                                  | LLM 절반 붕괴 — 기록만                      |
| 빌더 스크립트                     | `build_combined_student.py`, `build_swap_student.py`    | prune-combine / swap 재현                   |

---

## 9. 결론 & 다음 단계

**결론 (사내 파인튜닝 권고):**

- **backbone 압축은 depth-prune + warm-start + FT로.** teacher 가중치(비전-언어 정렬 포함)를 상속하므로 소량 데이터로 회복 O.
- **ViT는 절반(12층)까지 안전**(94.5%). **LLM은 완만히(24층 ~85%)까지만**; 절반(18층)·교체(swap)는 붕괴.
- **작은/빠른 모델을 위해 LLM을 통째로 바꾸지 말 것** — 호환 아키텍처(Qwen3-1.7B)라도 정렬 붕괴로 5%. 재정렬엔 대규모 pretraining 데이터 필요.

**추가 latency 레버 (권고 순):**

1. **Action expert flow-step distillation** (10 → 2–4 step) — 압축 후 최대 병목(action ~580ms). LLM 추가 압축보다 고효율.
2. **양자화**(fp16 fake-quant → INT8, 정확도 유지형) + **QNN/HTP export** 검증.
3. LLM은 24층 수준까지만 완만히 (원하면 step 증량으로 24층 ~90%).
4. 온디바이스 end-to-end 재측정 → 5–10fps 목표 대비 확인.
