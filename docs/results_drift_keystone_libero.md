# MolmoAct2 Drift + KeyStone — LIBERO 결과 요약

- 코드: `integrations/molmoact2/` (drift 목적함수), `vla_compress/distill/drift_loss.py`
- 학습: `integrations/molmoact2/scripts/train_molmoact2_libero_drift_ddp2.sh` — `allenai/MolmoAct2-LIBERO`에서 시작,
  drifting loss (G=8, action-dimension grouping, temps {0.02, 0.05, 0.2}, flow time t=0 pin),
  10,000 steps, eff batch 32 (2× B200, bs16), seed 1000, bf16. 소요 3h52m (1.4 s/step).
- 평가: `eval/libero/eval_molmoact2_drift_libero.sh` — 4 suites × 10 tasks × 20 ep = **800 ep/모델**,
  `num_inference_steps=1`, seed 1000, OSMesa 렌더링 (GridSampler 비교표와 동일 프로토콜).

## Part 1. LIBERO 성공률 (%)

| 모델 | 추론 | libero_10 | libero_goal | libero_object | libero_spatial | **OVERALL** |
|---|---|---|---|---|---|---|
| baseline (공식, no-prune) | 10-step FM | 95.0 | 95.5 | 99.5 | 98.5 | 97.1 |
| control (no-prune, 동일 레시피) | 10-step FM | 95.5 | 98.0 | 100.0 | 98.0 | 97.9 |
| GridSampler K=8 | 10-step FM | 86.0 | 88.5 | 98.0 | 95.5 | 92.0 |
| GridSampler K=16 | 10-step FM | 93.5 | 98.5 | 99.5 | 97.0 | 97.1 |
| GridSampler K=32 | 10-step FM | 95.0 | 95.0 | 100.0 | 96.5 | 96.6 |
| ViT 10L (비전 25→10층)* | 10-step FM | 90.0 | 94.0 | 100.0 | 100.0 | 96.0 |
| **Drift (본 작업)** | **1-step** | 94.5 | 97.5 | 99.5 | 99.0 | **97.6** |
| **Drift + KeyStone K=8/C=4 (본 작업)** | **1-step ×8** | 95.5 | 96.5 | 100.0 | 99.5 | **97.9** |

\* ViT 10L은 suite당 5 ep (모델 카드 수치, 나머지는 200 ep) — 직접 비교 시 주의.

**결론:** 1-step Drift가 10-step flow matching과 **대등(parity)** — baseline(97.1) 대비 +0.5%p,
control(97.9) 대비 -0.3%p (800 ep sampling noise 이내). KeyStone은 +0.25%p로 control과 동률.
GridSampler K=8의 정확도 절벽(92.0) 같은 손실 없이 action expert 적분을 10회→1회로 축소.

## Part 2. Module-wise latency (B200, batch=1, eager, CUDA graph off)

`benchmark/bench_module_latency_molmoact2.py`, warmup 3 / iters 20, CUDA events.

| 구성 | Vision (ms) | LLM (ms) | Action Head (ms) | 기타 (ms) | **TOTAL (ms)** | expert 호출 |
|---|---|---|---|---|---|---|
| 10-step FM (원본) | 6.89 | 19.18 | 228.27 | 6.28 | **260.62** | 11 |
| Drift 1-step | 6.67 | 18.77 | 26.88 | 4.32 | **56.64** | 2 |
| Drift 1-step + KeyStone K=8 | 6.71 | 19.14 | 28.11 | 6.36 | **60.32** | 2 |

- Action Head **228.3 → 26.9 ms (8.5×↓)**, 전체 **260.6 → 56.6 ms (4.6×↓)** — Drift-VLA(SmolVLA)의
  4.6× 배수와 일치. Vision/LLM은 불변(prefix 1회 계산 구조 유지).
- KeyStone(K=8)의 추가 비용 **+3.7 ms** — 후보 8개가 공유 KV 위 배치 expert 1패스로 생성되므로 거의 공짜.
- 참고 (IQ-9075 / Hexagon v73 on-device, VTP+QNN 페이지 코멘트): 10-step은 Action Head 580.3 ms,
  2-step unroll은 185.9 ms — 온디바이스에서도 action head가 스텝 수에 비례해 절감되는 동일 구조.

## 재현 커맨드

```bash
# 학습 (GPU 2,3)
HF_TOKEN=... WANDB_API_KEY=... integrations/molmoact2/scripts/train_molmoact2_libero_drift_ddp2.sh

# 평가 (1-step / +KeyStone)
POLICY_PATH=<ckpt>/checkpoints/010000/pretrained_model eval/libero/eval_molmoact2_drift_libero.sh full
POLICY_PATH=<...> KEYSTONE_K=8 KEYSTONE_C=4 eval/libero/eval_molmoact2_drift_libero.sh full

# 모듈별 latency
python benchmark/bench_module_latency_molmoact2.py --base-path allenai/MolmoAct2-LIBERO-LeRobot \
  --drift-path <ckpt> --keystone-k 8
```
