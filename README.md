# vla-compression-ondevice

온디바이스 로봇 파운데이션 모델(VLA) 경량화 코드입니다. 판단 1회 지연시간의 대부분은 두 구간에서 발생합니다.

| 구간 | 지연시간 결정 요인 | 경량화 기법 |
|---|---|---|
| Prefill (비전 인코더 + LLM) | 비전 토큰 수 | 비전 토큰 감축 (Grid-Sampler, 입력 해상도 조정) |
| 생성 헤드 (flow-matching action head) | 디노이징 스텝 수 | drift 손실 기반 1-step 생성 |

두 기법 모두 백본(비전 인코더·LLM) 구조를 바꾸지 않고, 원본 체크포인트에서 10k steps 미세조정으로 적용합니다.
대상 모델은 MolmoAct2, GR00T N1.7, Cosmos3-Edge입니다.

IITP 「(세부2) 온디바이스AI 사물 간 협력 행동(인지, 판단, 대응) 핵심기술 개발」(RS-2025-02263031)
과제의 ㈜노타 수행 결과물입니다.

## 구성

```
vla_compress/
  token_pruning/grid_sampler.py   Grid-Sampler: 연속 좌표 K개 예측 → bilinear 샘플링으로 K개 토큰 전달
  distill/drift_loss.py           drift 손실: 노이즈 → action chunk 1-step 생성 학습
  vit_prune/                      MolmoAct2 ViT 깊이·폭 프루닝 + 임베딩 KD
integrations/
  apply_overlay.sh                모듈과 정책 overlay를 LeRobot 체크아웃에 설치
  molmoact2/overlay/              MolmoAct2 정책(Grid-Sampler, drift 목적함수)
  molmoact2/scripts/              LIBERO·SO-101 학습 스크립트
  gr00t_n17/overlay/              GR00T N1.7 정책(drift 목적함수, 비전 토큰 수 설정)
  gr00t_n17/scripts/              GR00T N1.7 경량화 학습 스크립트
  cosmos3/overlay/                Cosmos3-Edge 정책(4-step + CFG 생성 헤드 → drift 1-step)
  cosmos3/scripts/                Cosmos3 drift 학습 스크립트, factory 등록 패치
eval/libero/                      LIBERO 4개 suite 평가
eval/so101/                       SO-101 open-loop 평가(Cosmos3)
benchmark/                        구간별 지연시간 측정
docs/                             MolmoAct2 drift LIBERO 결과
```

## 설치

LeRobot v0.5.2 기준으로 개발했습니다.

```bash
git clone https://github.com/huggingface/lerobot.git && cd lerobot && git checkout v0.5.2
pip install -e ".[libero]"
bash /path/to/vla-compression-ondevice/integrations/apply_overlay.sh "$PWD" all
```

`apply_overlay.sh`는 `grid_sampler.py`를 `lerobot/policies/active_token_sampler.py`로,
`drift_loss.py`를 `lerobot/policies/drifting_util.py`로 복사하고 정책 overlay를 덮어씁니다.

## 사용법

### MolmoAct2 + Grid-Sampler (LIBERO)

```bash
GRID_NUM_TOKENS=16 bash integrations/molmoact2/scripts/train_molmoact2_libero_grid_sampler.sh full
POLICY_PATH=<checkpoint>/pretrained_model bash eval/libero/eval_molmoact2_libero.sh full
```

`allenai/MolmoAct2-LIBERO`에서 시작해 10k steps, batch 32로 미세조정합니다. 이미지당 비전 토큰은 196 → K개입니다.

### MolmoAct2 1-step drift (LIBERO)

```bash
bash integrations/molmoact2/scripts/train_molmoact2_libero_drift_ddp2.sh
POLICY_PATH=<checkpoint>/pretrained_model bash eval/libero/eval_molmoact2_drift_libero.sh full
```

### GR00T N1.7

```bash
MODEL_PATH=<gr00t_n1_7_checkpoint> DATASET_REPO_ID=<lerobot_dataset> VARIANT=both \
  bash integrations/gr00t_n17/scripts/train_gr00t_n17_compressed.sh
```

| VARIANT | 비전 토큰/카메라 | 생성 헤드 |
|---|---|---|
| `fm` | 64 | flow matching 4-step |
| `tokens16` | 16 (입력 128×128) | flow matching 4-step |
| `drift` | 64 | drift 1-step |
| `both` | 16 | drift 1-step |

GR00T N1.7의 비전 토큰 수는 카메라당 (입력 크기/32)²이므로 `image_target_size_override`로 조정합니다.

### Cosmos3-Edge 1-step drift

```bash
git apply /path/to/vla-compression-ondevice/integrations/cosmos3/factory_register_cosmos3.patch   # LeRobot 체크아웃에서
MODEL_PATH=<4-step+CFG checkpoint> DATASET_REPO_ID=<so101_dataset> \
  bash integrations/cosmos3/scripts/train_cosmos3_drift.sh
python eval/so101/eval_cosmos3_openloop_so101.py --policy-path <checkpoint> --dataset-repo <so101_dataset> --output eval.json
```

기본 생성 헤드(4-step + CFG 3.0)로 학습한 체크포인트에서 시작해, drift 손실로 1-step 생성기를 학습합니다.

### 지연시간 측정

```bash
python benchmark/bench_module_latency_molmoact2.py \
  --base-path allenai/MolmoAct2-LIBERO-LeRobot --drift-path <drift_checkpoint> --out latency.json
```

## 결과

### MolmoAct2 + Grid-Sampler, LIBERO (모델당 800 에피소드)

| 이미지당 토큰 K | LIBERO 평균(%) | 판단 1회 GFLOPs | Jetson AGX Thor (ms) |
|---|---|---|---|
| 원본 196 | 97.9 (control) / 97.1 (공식) | 5,123 | 592.5 |
| 64 | 97.2 | 3,061 | 541.8 |
| 32 | 96.6 | 2,573 | 528.8 |
| 16 | 97.1 | 2,331 | 528.5 |
| 8 | 92.0 | 2,211 | 534.9 |

### MolmoAct2 1-step drift, LIBERO

10-step flow matching 97.1% → drift 1-step 97.6%. B200 eager 기준 판단 1회 260.6 ms → 56.6 ms.
상세는 [docs/results_drift_keystone_libero.md](docs/results_drift_keystone_libero.md)를 참고하세요.

### GR00T N1.7, LIBERO (suite당 500 에피소드)

| 구성 | 토큰/카메라 | 스텝 | LIBERO 평균(%) |
|---|---|---|---|
| 원본 (NVIDIA checkpoint) | 64 | 4 | 94.8 |
| Fine-tune control | 64 | 4 | 94.2 |
| 토큰 감축 | 16 | 4 | 93.3 |
| drift 1-step | 64 | 1 | 94.6 |
| 두 기법 동시 적용 | 16 | 1 | 94.0 |

### GR00T N1.7, Jetson AGX Thor 판단 1회 지연시간 (batch 1, 3회 중앙값)

| 구성 | 지연시간(ms) |
|---|---|
| NVIDIA TensorRT NVFP4 (참고) | 36.6 |
| 원본 4-step | 24.6 |
| drift 1-step | 16.7 |
| 두 기법 동시 적용 | 14.0 |

Thor 수치는 Nota 런타임(TensorRT 엔진·커스텀 커널)으로 측정했습니다. 이 런타임은 저장소에 포함하지 않으므로,
공개 코드로 측정한 값은 위 표와 다릅니다.

### Cosmos3-Edge, SO-101 open-loop (held-out 에피소드)

| 구성 | 스텝 | 행동 MAE | 지연시간 (32-action chunk) |
|---|---|---|---|
| 원본 (CFG 3.0) | 4 | 26.96 | 0.62 s |
| drift 1-step | 1 | 5.45 | 0.25~0.36 s |

B200 4장, 100k steps, 학습률 1e-5 고정.

## 포함하지 않은 것

- Nota 런타임(TensorRT 엔진, 커스텀 커널, Qualcomm QNN 번들)
- 학습한 체크포인트
- 내부 SO-101 데이터셋과 데이터셋 병합 도구

## 라이선스

Apache License 2.0. LeRobot(Hugging Face)과 MolmoAct2(Allen Institute for AI) 코드를 수정해 포함하며,
출처는 [NOTICE](NOTICE)에 적었습니다. GR00T N1.7 가중치는 NVIDIA 라이선스를 따릅니다.

## 참고문헌

- Y. Feng et al., "See What Matters: Differentiable Grid Sample Pruning for Generalizable Vision-Language-Action Model," ICML 2026.
- Y. Gao et al., "DriftingVLA: Native One-Step Vision-Language-Action Generation via Per-Dimension Temporal Drifting," arXiv:2608.29749, 2026.
- "MolmoAct2: Action Reasoning Models for Real-World Deployment," arXiv:2605.02881, 2026.
- NVIDIA, "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots," arXiv:2503.14734, 2025.
- B. Liu et al., "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning," NeurIPS Datasets and Benchmarks, 2023.

---

<sub>Copyright 2026 Nota Inc.</sub>
