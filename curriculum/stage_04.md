# Stage 4: 데이터 큐레이션 & 실전 LoRA / QLoRA 학습

- **사용 환경**: Google Colab 무료 T4 (`$0`)로 프로토타입 → 필요 시 RunPod(4090) / GCP(Spot L4)
- **핵심 도구**: [00_colab_t4_launcher.ipynb](../notebooks/00_colab_t4_launcher.ipynb), [sft_colab_t4_qlora.yaml](../configs/sft_colab_t4_qlora.yaml), `uv run llm-train`, W&B, HF Hub Private
- **왜 이걸 배우는가**: 실전 파인튜닝의 성패는 70%가 **데이터 품질**, 30%가 **하이퍼파라미터와 메모리 제어(QLoRA·gradient checkpointing·grad_accum)**에서 갈립니다. 이 단계에서 드디어 **나만의 캡스톤 주제**를 정하고 첫 진짜 LoRA 모델을 학습시킵니다.

---

## 1. 실험 전 소크라테스 예측 질문

1. 4B 모델을 `bf16`으로 올리면 가중치만 약 8GB인데, 왜 학습할 때는 8GB GPU에서 OOM(Out of Memory)이 날까? 가중치 외에 VRAM을 잡아먹는 3가지는 무엇인가?
2. `batch_size=1, grad_accum=8`은 `batch_size=8, grad_accum=1`과 수학적으로 무엇이 같고, VRAM 사용량과 속도는 어떻게 다른가?
3. Colab T4에서는 왜 `bf16`을 못 쓰고 `fp16`을 써야 하며, `gradient_checkpointing=True`를 켜면 무엇을 희생해서 VRAM을 아끼는가?
4. W&B에서 **train loss는 계속 내려가는데 eval loss가 다시 올라가기 시작하면** 지금 모델에 무슨 일이 일어나고 있는가?

---

## 2. 실습 및 실험 미션 (캡스톤 주제 확정!)

- **미션 A (파이프라인 개통)**: Colab 무료 T4에서 `sft_colab_t4_qlora.yaml` + `sample_sft.jsonl`을 끝까지 돌려 W&B 대시보드에 첫 loss 곡선 띄우기
- **미션 B (나만의 캡스톤 주제 & 데이터셋 제작)**:
  - 원하는 주제(도메인 Q&A / 말투·페르소나 / JSON 구조화 출력 등)를 확정하고, `data/my_capstone.jsonl`에 고품질 예시 50~100개(학습 85% / 검증 15%, `val_ratio: 0.15`) 구축
- **미션 C (통제 변수 실험 2회)**: **한 번에 값 하나씩만** 바꿔 W&B에서 비교
  - 실험 1: `r=8` vs `r=32` (또는 `learning_rate: 2e-4` vs `5e-5`)
  - 실험 2: Attention만 LoRA vs All-linear(Attention + MLP) LoRA
- **미션 D (안전 백업)**: 가장 잘 나온 어댑터를 `hub.push_to_hub: true`로 `03solpy/...` Private 리포에 업로드

---

## 3. Pass Gate (Stage 4 통과 기준)

- [ ] W&B에 최소 2개 이상의 비교 Run 기록 및 [LEARNING_LOG.md](../LEARNING_LOG.md)에 하이퍼파라미터별 결과 정리
- [ ] `03solpy/...` Hugging Face Private 저장소에 학습된 LoRA 어댑터 업로드 완료
- [ ] **구술 체크 (튜터에게 내 말로 설명)**:
  1. OOM이 났을 때 건드릴 수 있는 레버 4가지(양자화, `max_seq_length`, `batch_size`/`grad_accum`, `gradient_checkpointing`)
  2. 내 실험에서 train/eval loss 곡선과 실제 생성 결과를 보고 최적 체크포인트를 고른 근거
