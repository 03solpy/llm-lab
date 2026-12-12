# 오픈웨이트 LLM 해부 · LoRA · LLMOps 마스터 커리큘럼

> **목표**: Gemma · Inkling 같은 오픈웨이트 모델의 내부 원리를 밑바닥부터 이해하고, 직접 구동·개조·LoRA 파인튜닝해 **나만의 모델**을 만들고 **LangChain/LangGraph/LangSmith**로 운영·평가하는 역량을 기릅니다.
>
> **학습 방식**: 기한 없는 자율 마일스톤형(Stage 1~6) + **소크라테스식 문답법**

---

## 소크라테스식 학습 사이클 (모든 Stage 공통)

단순히 코드를 복붙해 실행만 하면 며칠 뒤 기억이 사라집니다. 매 Stage는 반드시 아래 4단계를 밟습니다.

1. **예측 (Predict)**: 코드를 돌리기 전에 *"이 값을 바꾸면 loss나 출력이 어떻게 될까?"*를 먼저 내 말로 예측합니다.
2. **실험 & 일부러 망가뜨리기 (Experiment & Break)**: TODO 코드를 직접 채우고, 의도적으로 실패 케이스(`zero_grad` 누락, mask 제거, LoRA B 랜덤 초기화 등)를 돌려 원인을 눈으로 확인합니다.
3. **설명 (Explain)**: AI 튜터([SOCRATIC_TUTOR.md](SOCRATIC_TUTOR.md))와 문답하며 핵심 원리를 자기 말로 설명합니다.
4. **통과 (Pass Gate)**: Stage별 통과 기준(코드 검증 + 실험 로그 + 구술 체크)을 넘으면 다음 Stage로 이동합니다.

---

## 전체 Stage 1 ~ 6 로드맵

| Stage | 주제 | 핵심 질문 (이걸 내 말로 답하면 통과) | 사용 환경 (비용) | 가이드 & 실습 | 상태 |
|---|---|---|---|---|---|
| **Stage 1** | PyTorch 학습 루프 & Autograd | *"역전파가 파라미터를 고치는 정확한 흐름은 무엇이고, `zero_grad()`를 빼면 왜 망가지는가?"* | 로컬 PC (`$0`) | [stage_01.md](stage_01.md) · [stage01 노트북](../notebooks/stage01_pytorch_training_loop.ipynb) | `[ ]` 진행 예정 |
| **Stage 2** | 밑바닥 미니 트랜스포머 (Mini-GPT) | *"Self-Attention의 Q/K/V, $\sqrt{d_k}$ 스케일링, Causal Mask는 각각 없으면 무슨 일이 벌어지는가?"* | 로컬 3060 Ti (`$0`) | [stage_02.md](stage_02.md) · [stage02 노트북](../notebooks/stage02_mini_transformer.ipynb) | `[ ]` 대기 |
| **Stage 3** | 오픈웨이트 모델 해부 & 수동 LoRA 개조 | *"Gemma/Inkling의 GQA·RoPE·MLP는 미니 GPT와 무엇이 다르고, LoRA에서 $B=0$ 초기화와 `merge()`는 왜 성립하는가?"* | 로컬 + Colab T4 (`$0`) | [stage_03.md](stage_03.md) · [01 해부 노트북](../notebooks/01_model_anatomy_and_manual_lora.ipynb) | `[ ]` 대기 |
| **Stage 4** | 데이터 큐레이션 & 실전 LoRA/QLoRA | *"4-bit QLoRA가 VRAM을 줄이는 원리는 무엇이고, `r`/`alpha`/`lr`/데이터 품질이 W&B loss에 어떤 흔적을 남기는가?"* | Colab T4 (`$0`) → RunPod/GCP | [stage_04.md](stage_04.md) · `llm-train` | `[ ]` 대기 |
| **Stage 5** | 모델 개조 심화 · 병합 · GGUF 로컬 구동 | *"Base와 Instruct 모델은 토크나이저·채팅 템플릿·손실 마스킹이 어떻게 다르고, 병합 후 4비트 양자화(GGUF)하면 무엇을 얻고 잃는가?"* | Colab/RunPod → 로컬 3060 Ti | [stage_05.md](stage_05.md) · `llm-merge` · Ollama | `[ ]` 대기 |
| **Stage 6** | LLMOps: LangChain · LangGraph · A/B 평가 | *"내가 만든 LoRA 모델이 원본보다 실제로 나아졌음을 LangSmith 트레이스와 정량 A/B 평가로 어떻게 증명하는가?"* | 로컬 3060 Ti + LangSmith 무료 (`$0`) | [stage_06.md](stage_06.md) · [02 LLMOps 노트북](../notebooks/02_llmops_langchain_eval.ipynb) · `llm-ops` | `[ ]` 대기 |

---

## 시작하는 법

1. VS Code에서 `d:\FineTuning`을 엽니다.
2. [curriculum/stage_01.md](stage_01.md)의 **실험 전 예측 질문**을 먼저 읽고 답을 생각해 봅니다.
3. 채팅창에서 에이전트에게 **"Stage 1 소크라테스 튜터링 시작하자"**라고 말하면 [SOCRATIC_TUTOR.md](SOCRATIC_TUTOR.md) 규칙에 따라 1:1 문답과 실습 가이드를 진행합니다.
4. 각 Stage를 마칠 때마다 위 표의 `[ ]`를 `[x]`로 바꾸고 [LEARNING_LOG.md](../LEARNING_LOG.md)에 실험 기록을 남깁니다.
