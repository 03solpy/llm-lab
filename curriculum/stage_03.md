# Stage 3: 오픈웨이트 모델(Gemma · Inkling · Qwen) 해부 & 수동 LoRA 개조

- **사용 환경**: 로컬 PC + Colab 무료 T4 (`$0`)
- **핵심 도구**: `uv run llm-inspect`, [manual_lora.py](../src/llm_lab/lora/manual_lora.py), [01_model_anatomy_and_manual_lora.ipynb](../notebooks/01_model_anatomy_and_manual_lora.ipynb)
- **왜 이걸 배우는가**: Stage 2의 미니 GPT와 최신 오픈웨이트 모델(Gemma, Inkling, Qwen 등)의 차이를 정확히 짚고, PEFT 라이브러리에 의존하기 전에 **LoRA 행렬($W + \frac{\alpha}{r}BA$)을 순수 PyTorch로 직접 주입·학습·병합**해 보며 모델 개조 감각을 완전히 내 것으로 만듭니다.

---

## 1. 실험 전 소크라테스 예측 질문

1. 최신 오픈웨이트 모델이 표준 MHA 대신 **GQA(Grouped-Query Attention)**를 쓰는 이유는 추론 시 어떤 자원(연산 vs 메모리 대역폭/KV 캐시)을 아끼기 위해서인가?
2. `uv run llm-inspect <model_id> --load-meta`는 10GB짜리 모델을 어떻게 RAM/VRAM 0바이트로 뼈대만 올릴 수 있을까?
3. LoRA에서 행렬 $A$는 랜덤(Kaiming), 행렬 $B$는 **0으로 초기화**한다. 만약 둘 다 0으로 초기화하거나, 반대로 둘 다 랜덤으로 초기화하면 어떤 문제가 각각 생길까?
4. 학습이 끝난 LoRA 어댑터를 `merge()`로 원본 가중치 $W$에 더해 버리면 추론 속도와 출력 값은 어떻게 변하는가?

---

## 2. 실습 및 '일부러 망가뜨리기' 미션

- **미션 A (오픈웨이트 비교 해부)**: `uv run llm-inspect <model_id> --load-meta`로 최소 2개 모델(예: `Qwen/Qwen2.5-3B`와 `google/gemma-3-4b-it` 또는 Inkling 계열)의 `gqa_ratio`, `hidden_act`, `intermediate_size`, `nn.Linear` 모듈 이름을 비교 표로 정리
- **미션 B (수동 LoRA 해부)**: [01_model_anatomy_and_manual_lora.ipynb](../notebooks/01_model_anatomy_and_manual_lora.ipynb) 실행 및 [manual_lora.py](../src/llm_lab/lora/manual_lora.py) 코드 한 줄씩 추적
- **미션 C (Activation Hook 관찰)**: `register_layer_hooks()`를 사용해 실제 forward pass 중 레이어별 활성값 L2 norm이 어떻게 변하는지 관찰
- **망가뜨리기 실험**: `LoRALinear`에서 `lora_B`를 0이 아니라 `torch.randn`으로 바꾼 뒤 step 0 출력이 원본과 얼마나 어긋나는지 직접 측정

---

## 3. Pass Gate (Stage 3 통과 기준)

- [ ] 오픈웨이트 모델 2개 이상의 구조 비교 표를 [LEARNING_LOG.md](../LEARNING_LOG.md)에 기록
- [ ] `uv run pytest`로 `manual_lora.py`의 zero-init & merge/unmerge 동치성 테스트 통과
- [ ] **구술 체크 (튜터에게 내 말로 설명)**:
  1. Stage 2 Mini-GPT와 최신 오픈웨이트 모델의 핵심 차이 3가지 (GQA, RoPE, SwiGLU/GeGLU MLP, RMSNorm)
  2. LoRA의 `r`(rank)과 `alpha`가 학습 파라미터 수와 업데이트 크기($\alpha/r$)에 미치는 영향
  3. Attention(`q/k/v/o_proj`)만 LoRA를 붙일 때와 MLP(`gate/up/down_proj`)까지 다 붙일 때의 트레이드오프
