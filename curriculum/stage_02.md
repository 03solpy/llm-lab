# Stage 2: 밑바닥에서 미니 트랜스포머(Mini-GPT) 만들기

- **사용 환경**: 로컬 PC (RTX 3060 Ti 8GB 또는 CPU, `$0`)
- **실습 노트북**: [notebooks/stage02_mini_transformer.ipynb](../notebooks/stage02_mini_transformer.ipynb)
- **왜 이걸 배우는가**: 오픈웨이트 LLM은 거대한 블랙박스가 아니라 **Token Embedding + (Self-Attention + MLP) × N층 + LM Head**의 반복입니다. 100줄짜리 Mini-GPT를 직접 짜서 글자를 생성해 보면, Stage 3에서 Gemma나 Inkling의 코드를 열었을 때 모든 모듈 이름이 한눈에 읽힙니다.

---

## 1. 실험 전 소크라테스 예측 질문

1. 언어 모델이 다음 토큰을 예측할 때, 입력 문장의 길이가 $T$라면 **Causal Mask(하삼각 마스크)**를 씌우지 않으면 학습 중 무슨 반칙이 일어날까?
2. Attention 점수 $Q K^T$를 왜 굳이 $\sqrt{d_k}$로 나눈 뒤에 `softmax`를 통과시킬까? 안 나누면 `softmax` 출력과 gradient는 어떻게 될까?
3. 트랜스포머 블록에서 `x = x + attn(norm(x))`처럼 **Residual Connection(잔차 연결)**을 더해 주는 이유는 무엇인가?
4. Cross-Entropy Loss가 `ln(vocab_size)` 근처에서 시작한다는 말은 수학적으로 어떤 상태를 뜻하는가?

---

## 2. 실습 및 '일부러 망가뜨리기' 미션

[stage02_mini_transformer.ipynb](../notebooks/stage02_mini_transformer.ipynb)의 `TODO` 빈칸을 채워 초소형 문자 단위 Mini-GPT를 학습시키세요.

- **미션 A**: `CausalSelfAttention` 클래스의 `TODO` 구현 (Q/K/V 투영, $\sqrt{d_k}$ 스케일링, `-inf` 마스크, softmax, V 가중합)
- **미션 B**: `TransformerBlock` (Pre-Norm + Residual + MLP)과 `MiniGPT` 조립 후 짧은 한국어/영어 텍스트 코퍼스로 300스텝 학습
- **미션 C**: `generate()` 함수에 `temperature`를 조절하며 다음 토큰 샘플링 확인
- **망가뜨리기 실험**: Causal Mask 한 줄을 주석 처리하고 학습했을 때 *학습 loss는 0에 가까워지는데 생성 결과는 엉망이 되는 현상*을 직접 확인

---

## 3. Pass Gate (Stage 2 통과 기준)

- [ ] `stage02_mini_transformer.ipynb`의 모든 `TODO` 및 shape/mask `assert` 통과
- [ ] Mini-GPT 학습 loss가 초기 `ln(vocab_size)` 대비 뚜렷하게 내려가고, 패턴을 흉내 낸 텍스트를 생성함
- [ ] **구술 체크 (튜터에게 내 말로 설명)**:
  1. `Q`, `K`, `V` 행렬의 shape 변화 (`(B, T, C)` → `(B, n_head, T, head_dim)`)
  2. Causal Mask를 빼면 왜 학습 loss만 좋아지고 실제 생성은 망가지는지
  3. `temperature`가 0에 가까울 때 vs 2.0일 때 확률 분포가 어떻게 달라지는지
