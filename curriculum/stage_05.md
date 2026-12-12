# Stage 5: 모델 개조 심화 · 어댑터 병합 · GGUF 양자화 & 로컬 구동

- **사용 환경**: Colab/RunPod(병합·GGUF 변환) → 로컬 PC RTX 3060 Ti 8GB (Ollama 구동, `$0`)
- **핵심 도구**: `uv run llm-merge`, [src/llm_lab/serve/README.md](../src/llm_lab/serve/README.md), Ollama / vLLM
- **왜 이걸 배우는가**: 학습만 하고 체크포인트를 방치하면 내 모델이 아닙니다. Chat Template과 Base/Instruct 차이를 다루고, LoRA를 원본 가중치에 병합(`merge`) → `Q4_K_M` GGUF로 양자화해 **내 PC(RTX 3060 Ti)에서 오프라인으로 직접 대화**할 수 있어야 모델 제작의 한 사이클이 완성됩니다.

---

## 1. 실험 전 소크라테스 예측 질문

1. Base 모델(예: `Qwen2.5-3B`, `Inkling 2 Mini Base`)에 Chat Template을 적용하지 않고 질문만 넣으면 왜 답변을 멈추지 않고 문서를 이어 쓰거나 질문을 스스로 만들어 낼까?
2. SFT 학습 시 보통 **User 프롬프트 토큰에는 loss를 계산하지 않고(`-100` 마스킹) Assistant 응답 토큰에만 loss를 계산**한다. 왜 그럴까?
3. 4-bit QLoRA로 학습한 어댑터를 `merge`할 때는 왜 4-bit 모델에 바로 더하지 않고, 원본 모델을 `bf16`/`fp16`으로 다시 불러와 병합할까?
4. 병합된 `fp16` 모델을 `Q4_K_M`(4비트 GGUF)로 양자화하면 파일 크기와 추론 속도, 출력 품질은 각각 어떻게 변하는가?

---

## 2. 실습 미션

- **미션 A (토크나이저·템플릿 해부)**: Base 모델과 Instruct 모델의 `tokenizer.apply_chat_template()` 결과와 `eos_token` / special tokens 차이를 코드로 출력해 비교
- **미션 B (병합)**: `uv run llm-merge`로 Stage 4에서 학습한 내 LoRA 어댑터를 원본 모델에 병합
- **미션 C (GGUF 변환 & 로컬 구동)**: [serve/README.md](../src/llm_lab/serve/README.md) 절차에 따라 `Q4_K_M` GGUF로 변환하고 로컬 PC의 Ollama에 `my-custom-llm`으로 등록해 대화 테스트
- **미션 D (선택 — 클라우드 서빙)**: RunPod/GCP에서 `vllm serve ... --enable-lora`로 병합 없이 동적 LoRA 어댑터 서빙 체험

---

## 3. Pass Gate (Stage 5 통과 기준)

- [ ] 로컬 RTX 3060 Ti(Ollama)에서 내가 학습한 `my-custom-llm`이 정상 응답함
- [ ] 동일한 질문 3개에 대해 원본 모델 vs 내 로컬 모델의 출력 차이를 [LEARNING_LOG.md](../LEARNING_LOG.md)에 기록
- [ ] **구술 체크 (튜터에게 내 말로 설명)**:
  1. Base → SFT → DPO/RL(Post-training) 각 단계가 모델의 행동을 어떻게 바꾸는지
  2. 동적 LoRA 서빙(vLLM `--enable-lora`)과 정적 병합(Merge + GGUF)을 각각 언제 선택해야 하는지
