# vla_compress/vit_prune — ViT 프루닝 + KD 재현 팩

이 폴더만으로 본 모델을 teacher(`allenai/MolmoAct2-LIBERO`)에서 재현할 수 있습니다.

| 파일                                      | 역할                                                         |
| ----------------------------------------- | ------------------------------------------------------------ |
| `TRAINING.md`                             | **구성별 아키텍처·학습·변환 가이드** (단계별 명령 전체)      |
| `EXPERIMENTS.md`                          | 전체 실험 기록 (방법 비교·사다리·negative results 포함)      |
| `vit_snr.py`                              | teacher ViT 층별 SNR 측정 → keep-set 산출                    |
| `vit_snr_result.json`                     | **keep-set 확정본** (keep12/10/8) — 재현 필수                |
| `vit_width_channels.json`                 | **FFN top-2560 채널 확정본** — 재현 필수 (ViT8L-FFN2560용)   |
| `kd_train_vit.py`                         | Stage-1 embed-KD (`--keep_json` / `--ffn_dim` / `--init_vb`) |
| `build_vit_snr.py` / `build_vit_width.py` | 학생 조립 (prune + warm-start + KD overlay)                  |
| `build_release.py`                        | FT 가중치 주입 → standalone HF 체크포인트 패키징             |
| `../../benchmark/profile_molmoact2.py`                    | 공용 유틸 (bf16 패치·입력 생성) — kd/snr 스크립트가 import   |

⚠️ 데이터·체크포인트 경로는 작업 디렉터리 `./work/` 기준으로 적혀 있습니다.
재현 시 상단의 `TEACHER`/`DS` 경로를 환경에 맞게 수정하세요.
task-FT(Stage-2)와 평가는 lerobot 기반이며 명령 전문은 `TRAINING.md` §2.2 참조.
