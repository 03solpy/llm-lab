# Stage 1: PyTorch 학습 루프 & Autograd 체화

- **사용 환경**: 로컬 PC (CPU 또는 RTX 3060 Ti, `$0`)
- **실습 노트북**: [notebooks/stage01_pytorch_training_loop.ipynb](../notebooks/stage01_pytorch_training_loop.ipynb)
- **왜 이걸 배우는가**: 수십억 파라미터짜리 Gemma·Inkling 모델도 결국 본질은 `forward → loss → zero_grad → backward → step` 5줄의 반복입니다. 이 5줄을 손으로 짜 보고 일부러 망가뜨려 봐야 나중에 QLoRA에서 loss가 안 떨어지거나 NaN이 터졌을 때 원인을 바로 짚을 수 있습니다.

---

## 1. 실험 전 소크라테스 예측 질문 (코드를 돌리기 전에 먼저 답해 보기)

1. 텐서 `x`의 shape이 `(4, 8)`이고 선형 레이어 `nn.Linear(8, 16)`을 통과하면 출력 shape은 무엇이 되고, 내부 가중치 행렬 `W`의 파라미터 수는 몇 개인가?
2. `loss.backward()`는 파라미터 값을 직접 바꾸는가, 아니면 다른 무언가를 계산해 저장하는가?
3. 학습 루프에서 `optimizer.zero_grad()`를 빼먹으면 매 스텝마다 어떤 일이 벌어질까?
4. 학습률(`lr`)을 `0.0001`, `0.05`, `10.0`으로 바꿀 때 loss 곡선은 각각 어떤 모양이 될까?

---

## 2. 실습 및 '일부러 망가뜨리기' 미션

[stage01_pytorch_training_loop.ipynb](../notebooks/stage01_pytorch_training_loop.ipynb)의 `TODO` 빈칸을 직접 채우고 `assert` 검증을 통과하세요.

- **미션 A (수동 autograd)**: `nn.Module` 없이 `w`, `b` 텐서만으로 $y = 3x - 2$를 맞추는 경사하강법 구현
- **미션 B (표준 학습 루프)**: `nn.Linear` + `MSELoss` + `AdamW`로 비선형 데이터(2층 MLP) 학습 루프 완성
- **망가뜨리기 실험 1**: `optimizer.zero_grad()`를 주석 처리하고 실행해 gradient가 어떻게 누적되는지 관찰
- **망가뜨리기 실험 2**: `lr = 10.0`으로 올려 loss가 발산(`inf`/`nan`)하는 순간 관찰
- **망가뜨리기 실험 3**: 추론(평가) 시 `with torch.no_grad():`를 넣을 때와 뺄 때 `requires_grad`·메모리 차이 확인

---

## 3. Pass Gate (Stage 1 통과 기준)

- [ ] `stage01_pytorch_training_loop.ipynb`의 모든 `TODO` 셀과 `assert` 통과
- [ ] 망가뜨리기 실험 3종의 결과를 [LEARNING_LOG.md](../LEARNING_LOG.md)에 한 줄씩 기록
- [ ] **구술 체크 (튜터에게 내 말로 설명)**:
  1. `backward()`와 `optimizer.step()`의 역할 차이
  2. `zero_grad()`가 기본값으로 자동 초기화되지 않고 굳이 수동으로 호출하게 설계된 이유 *(힌트: Stage 4의 `gradient_accumulation_steps`와 연결됩니다!)*
