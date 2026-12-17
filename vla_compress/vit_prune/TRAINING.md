# MolmoAct2 ViT 압축 배포 가이드 — 구성별 아키텍처 / 학습 / 변환 방법

대상: `allenai/MolmoAct2-LIBERO` (5.44B VLA)의 Vision Encoder 압축 배포 구성
작성일: 2026-07-06 · 검증: LIBERO 4-suite × 5ep (seed 1000, 200 episodes) · 학습: H200 1장
전체 실험 기록은 [docu3](docu3_backbone_distill_draft.md) 참조. 본 문서는 **재현·배포용 실무 가이드**.

---

## 0. 배포 구성 요약 (Pareto)

| 구성                 | ViT               | 파라미터(ViT) | 온디바이스 추정\* | 가속     | LIBERO    | 선택 기준       |
| -------------------- | ----------------- | ------------- | ----------------- | -------- | --------- | --------------- |
| **T** (teacher)      | 25L, FFN 4304     | 439M          | ~1103 ms          | 1×       | 99.0%     | 기준선/마스터   |
| **A** 정확도 우선 ⭐ | **10L**, FFN 4304 | ~210M         | **~440 ms**       | 2.5×     | **96.0%** | 정확도 크리티컬 |
| **B** 효율 우선 ⭐   | **8L, FFN 2560**  | **148M**      | **~268 ms**       | **4.1×** | **94.0%** | fps 크리티컬    |

\*온디바이스: IQ-9075(Hexagon v73) 층당 ~42ms 실측 기반 선형 추정 + FFN 연산비율(58.6%) 반영. 실측은 QNN export 후 확인 필요.
LLM/Action expert는 **변경 없음**(전 구성 동일) — 사내 VTP(Grid-Sampler)가 LLM→33%/AE→61%를 담당하므로 조합 배포.

---

## 1. 공통 레시피 (3-Stage: Prune → embed-KD → task-FT)

모든 구성은 동일한 3단계로 만들어진다. **방법 비교 실험 결과, 이 단순 레시피가 최신 기법(탐색/병합)을 모두 이겼다** (docu3 §4.1.3).

```
[Stage 0. Prune + warm-start]
  teacher ViT 25층에서 SNR 기반 keep-set 층만 골라 가중치 그대로 상속
  (B구성은 FFN 채널도 activation-aware로 top-K 슬라이스)
          │
[Stage 1. embed-KD]  ← 필수 (생략 시 −24%p)
  frozen teacher의 connector 출력 임베딩 [N,2560]을 타깃으로
  student vision_backbone(ViT+connector)만 학습 (loss = relMSE + 1−cos)
  수렴 기준: cosine ≥ 0.96, 3000 step/배치16, ~50분
          │
[Stage 2. task-FT]
  전체 모델(5B급) LIBERO action label full fine-tune (flow-matching loss)
  6000 step/배치32, ~5.2시간
          │
[Stage 3. eval]
  lerobot-eval 4-suite × 5ep, seed 1000
```

### 전체 모델 아키텍처 (공통 골격)

```
이미지 2장(agentview+wrist, 378²)                        task 텍스트
   │ patch14 → Linear patch-embed (588→1152) + pos-emb        │
   ▼                                                          ▼
┌──────────────────┐                                    ┌──────────┐
│ ViT resblocks    │ ← 구성별로 층수/FFN폭이 다름         │ tokenizer │
│ (hidden 1152,    │                                    └────┬─────┘
│  16 heads)       │                                         │
└───┬──────────────┘                                         │
    │ 층별 hidden 리스트에서 taps [-1,-4] 2개 추출·concat (1152×2)
    ▼
┌──────────────────┐
│ connector        │  image_pooling_2d(attn) → projector MLP (→2560)
└───┬──────────────┘
    ▼
┌─────────────────────────────────────────────┐
│ LLM: Qwen3-4B (36L, hidden 2560, 32Q/8KV)   │ ← 전 구성 동일 (VTP 담당)
└───┬─────────────────────────────────────────┘
    │ 층별 KV cache (per-layer)
    ▼
┌─────────────────────────────────────────────┐
│ Action Expert: 36블록 flow-matching (768d)   │ ← 전 구성 동일 (VTP 담당)
│  ← LLM 층별 KV에 cross-attention             │
└───┬─────────────────────────────────────────┘
    ▼
 action chunk (10 step × 7 DoF)
```

### 공통 환경

```bash
source ./work/env.sh          # HF_HOME 등
# KD/빌드: molmoact2/.venv (torch 2.5.1, transformers 4.57.6)
# FT/평가: molmoact2/lerobot/.venv (uv sync --extra libero --extra training)
export MUJOCO_GL=egl
```

⚠️ 운영 주의 (docu3 §7.4): 장시간 학습은 `setsid nohup bash run.sh > log 2>&1 &`로 세션과 분리 / lerobot 체크포인트의 `training_state/`(optimizer, ~42GB)는 저장 직후 삭제 / `save_freq=steps`로 최종 1회만 저장.

---

## 2. 구성 A — ViT-10L (정확도 우선, 96.0%)

### 2.1 아키텍처

teacher 25층 중 **SNR 기반 10층만 유지**: `keep10 = [0,1,2,3,5,6,7,8,9,24]`
(SNR 분석: 초기층 0–9가 특징 형성(저SNR=중요), 10–23은 미세 refine(고SNR=중복) → 초기 위주 유지 + connector tap용 최종층)

```
teacher: L0 L1 L2 L3 L4 L5 L6 L7 L8 L9 L10 ... L23 L24
          ●  ●  ●  ●  ✗  ●  ●  ●  ●  ●  ✗ (전부 제거) ●
                                                        │
student:  s0 s1 s2 s3 s4 s5 s6 s7 s8 s9  ── taps: s9(-1), s6(-4)
```

| 항목                 | teacher          | **구성 A**              |
| -------------------- | ---------------- | ----------------------- |
| resblocks            | 25 (27 선언)     | **10**                  |
| hidden / heads / FFN | 1152 / 16 / 4304 | 동일                    |
| connector taps       | 원본 vit_layers  | **[-1,-4]** (10층 기준) |
| ViT 파라미터         | 439M             | **~210M**               |

### 2.2 빌드 & 학습 (3단계 명령)

```bash
cd ./work/molmoact2

# [사전 1회] SNR 계산 → keep-set 산출 (이미 vit_snr_result.json에 캐시됨)
uv run python ./work/vit_snr.py --n 48 --targets 12,10,8

# [Stage 1] embed-KD (~50분): teacher 임베딩에 정렬, cosine≥0.96 확인
uv run python ./work/kd_train_vit.py \
  --depth 10 --keep_json ./work/vit_snr_result.json \
  --steps 3000 --batch_size 16 --lr 1e-4 --warmup 50 --save_every 1000 \
  --save ./work/student_snr10_kd

# [Stage 0+조립] prune+warm-start + KD된 vision_backbone overlay → HF 체크포인트
uv run python ./work/build_vit_snr.py --vit_depth 10 \
  --vb ./work/student_snr10_kd/vision_backbone.pt \
  --out ./work/student_snr10kd

# [Stage 2] task-FT (~5.2h)
cd lerobot && uv run accelerate launch --num_processes=1 --mixed_precision=bf16 \
  -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=allenai/MolmoAct2-LIBERO-Dataset --dataset.root=<snapshot> \
  --dataset.video_backend=pyav --dataset.image_transforms.enable=true \
  --policy.type=molmoact2 --policy.checkpoint_path=<student_snr10kd> \
  --policy.action_mode=both --policy.chunk_size=10 --policy.n_action_steps=10 \
  --policy.control_mode="delta end-effector pose" --policy.num_flow_timesteps=8 \
  --policy.model_dtype=bfloat16 --policy.gradient_checkpointing=true --policy.freeze_embedding=true \
  --steps=6000 --batch_size=32 --save_freq=6000

# [Stage 3] 평가
uv run lerobot-eval --policy.path=<ft>/checkpoints/006000/pretrained_model \
  --policy.inference_action_mode=continuous --policy.model_dtype=bfloat16 \
  --env.type=libero --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --env.camera_name_mapping='{"agentview_image":"image","robot0_eye_in_hand_image":"wrist_image"}' \
  --eval.batch_size=1 --eval.n_episodes=5 --seed=1000
```

### 2.3 검증 결과·산출물

| suite  | spatial | object | goal | long | **전체**  |
| ------ | ------- | ------ | ---- | ---- | --------- |
| 성공률 | 100     | 100    | 94   | 90   | **96.0%** |

- 체크포인트: `ft_snr10kd/checkpoints/006000/pretrained_model` (9.8GB)
- KD 중간산출: `student_snr10_kd/vision_backbone.pt` (재조립용)
- 참고 지표: KD cosine 0.96(step2000), FT final loss 1.049

---

## 3. 구성 B — ViT-8L + FFN 40%컷 (효율 우선, 94.0%)

### 3.1 아키텍처 (depth + width 이중 프루닝)

**depth**: `keep8 = [0,1,2,6,7,8,9,24]` / **width**: 각 층 FFN 4304→**2560** (activation-aware 채널 선택)

```
teacher: L0 L1 L2 L3 L4 L5 L6 L7 L8 L9 L10 ... L23 L24
          ●  ●  ●  ✗  ✗  ✗  ●  ●  ●  ●  ✗ (전부 제거) ●
                                                        │
student:  s0 s1 s2 s3 s4 s5 s6 s7  ── taps: s7(-1), s4(-4)

각 유지층 내부 (width 프루닝):
  attention: wq/wk/wv/wo [1152×1152] — 변경 없음 (head 프루닝은 modeling 코드
             _merge_heads가 hidden_size로 hardcode reshape라 코드패치 필요 → 제외)
  FFN:       w1 [4304→2560, 1152] / w2 [1152, 4304→2560]
             채널 선택 = E[|GELU(w1·x)_c|] × ‖w2[:,c]‖₂ (LIBERO 프레임 48장 실측)
```

| 항목             | teacher   | **구성 B**              |
| ---------------- | --------- | ----------------------- |
| resblocks        | 25        | **8**                   |
| FFN intermediate | 4304      | **2560**                |
| hidden / heads   | 1152 / 16 | 동일                    |
| ViT 파라미터     | 439M      | **147.9M**              |
| 블록당 연산      | 1×        | ~0.765× (FFN 컷 −23.5%) |

### 3.2 빌드 & 학습

```bash
cd ./work/molmoact2

# [사전 1회] FFN 채널 중요도 → top-2560 선택 (vit_width_channels.json 캐시, keep8⊂keep10이라 재사용)
# build_vit_width.py가 캐시 없으면 자동 계산

# [Stage 0] width-pruned 초기 vision_backbone 추출
uv run python ./work/build_vit_width.py \
  --vit_depth 8 --ffn_dim 2560 --save_vb ./work/vb_width8_init.pt

# [Stage 1] embed-KD — width 초기값에서 시작 (--init_vb + --ffn_dim 필수)
uv run python ./work/kd_train_vit.py \
  --depth 8 --keep_json ./work/vit_snr_result.json \
  --ffn_dim 2560 --init_vb ./work/vb_width8_init.pt \
  --steps 3000 --batch_size 16 --lr 1e-4 --warmup 50 --save_every 1000 \
  --save ./work/student_width8_kd

# [조립]
uv run python ./work/build_vit_width.py --vit_depth 8 --ffn_dim 2560 \
  --vb ./work/student_width8_kd/vision_backbone.pt \
  --out ./work/student_width8kd

# [Stage 2, 3] 구성 A와 동일 (checkpoint_path만 교체)
```

### 3.3 검증 결과·산출물

| suite  | spatial | object | goal | long | **전체**  |
| ------ | ------- | ------ | ---- | ---- | --------- |
| 성공률 | 98      | 96     | 96   | 86   | **94.0%** |

- 체크포인트: `ft_width8kd/checkpoints/006000/pretrained_model` (9.6GB)
- 채널 선택: `vit_width_channels.json` (teacher 층 id 기준, 재현 필수 보존)
- 참고 지표: KD cosine 0.963, FT final loss 1.112

---

## 4. (참고) 기타 검증된 구성

| 구성                       | 결과           | 비고                                       |
| -------------------------- | -------------- | ------------------------------------------ |
| ViT-12L (SNR+KD)           | 95.5% @ ~530ms | 보수적 선택지 (KD pt: `student_snr12_kd/`) |
| ViT-8L (width 없음)        | 94.5% @ ~350ms | B와 동률권이나 latency 열세                |
| LLM 24층 동반 프루닝       | 85.0%          | VTP가 LLM을 담당하므로 비권장              |
| ~~LLM swap (Qwen3-1.7B)~~  | 5.0% ❌        | 정렬 붕괴 — 금지                           |
| ~~병합 init (MKA/LaCo류)~~ | 85.0% ❌       | healing 하에서 역효과 — 금지               |

---

## 5. 사내 데이터 파인튜닝 절차 (teacher-master loop)

압축 모델은 **배포 산출물**, 개발은 **풀 teacher에서** (근거: docu3 §4.3 swap 붕괴 + KD 앵커 필요성):

```
[새 데이터 수집]
   ▼
1. 풀 teacher(25L)를 새 데이터로 FT  ──→ 성능 상한(reference) 확보
   ▼
2. keep-set 재사용 (재탐색 불필요 — 방법 비교상 healing이 선택차 흡수)
   ▼
3. Stage 1: embed-KD — 타깃 = "새 데이터로 FT된 teacher"의 connector 출력,
            calib 이미지 = 새 도메인 프레임
   ▼
4. Stage 2: task-FT — 새 데이터 action label
   ▼
5. eval → teacher 대비 gap 확인 (기대: −2~5%p) → 배포
```

- 도메인 변화가 작으면 지름길: 기존 A/B 체크포인트에 새 데이터 직접 FT (+원본 teacher embed-KD 병행 권장).
- FT 하이퍼파라미터는 §2.2 그대로 시작 (batch 32·6k step·bf16, 데이터 규모에 비례해 step 조정).

---

## 6. 온디바이스(QNN) 변환 참고

- 본 구성들은 **구조만 축소**된 표준 MolmoAct2 아키텍처 → 기존 팀 QNN 변환 플로우(ViT export)가 **그대로 적용** 가능 (연산자 변화 없음, 층수/FFN 차원만 감소).
- 조합 기대치: 구성 B ViT(~268ms) + VTP 적용 LLM/AE(각 33%/61% 수준) → 파이프라인 대략 ~1.0s급(≈1fps) 예상. **실측 검증 필요** (다음 페이즈).
- 남은 fps 레버: action expert flow-step distillation(10→2-4 step), INT8/INT4 양자화(퀄컴향 별도 트랙).

---

## 7. 파일 인벤토리 (재현 필수 보존물)

| 파일                                                                                      | 역할                                               |
| ----------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `vit_snr.py`                                                                              | 층별 SNR 측정 → keep-set 산출                      |
| `vit_snr_result.json`                                                                     | **keep12/10/8 확정본** (재현 필수)                 |
| `vit_width_channels.json`                                                                 | **FFN top-2560 채널 확정본** (재현 필수)           |
| `kd_train_vit.py`                                                                         | Stage-1 embed-KD (--keep_json/--ffn_dim/--init_vb) |
| `build_vit_snr.py`                                                                        | 구성 A 조립 (prune+warm-start+KD overlay)          |
| `build_vit_width.py`                                                                      | 구성 B 조립 (+FFN 슬라이스, --save_vb/--vb)        |
| `ft_snr10kd/.../pretrained_model`                                                         | **구성 A 최종 모델 (96.0%)**                       |
| `ft_width8kd/.../pretrained_model`                                                        | **구성 B 최종 모델 (94.0%)**                       |
| `vit_keepset_search.py`, `build_vit_merge.py`, `bi_result.json`, `vit_search_result.json` | 방법 비교 실험 재현용 (배포엔 불필요)              |
| `run_*.sh`                                                                                | 파이프라인 러너 (setsid 세션분리 패턴)             |
