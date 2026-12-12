# LLM 실험 기록 (LEARNING_LOG)

실험할 때마다 설정을 **한 번에 하나씩만** 바꾸고 결과를 남겨 두세요. 실패한 실험과 OOM 기록이 나중에 가장 큰 자산이 됩니다.

| 날짜 | Run Name | 모델 | 클라우드 / GPU | 변경한 하이퍼파라미터 / 개조 내용 | 결과 (Loss / 시간 / 체감 품질) | W&B / HF Hub 링크 |
|---|---|---|---|---|---|---|
| (예시) 2026-12-13 | gemma3-4b-qlora-v1 | google/gemma-3-4b-it | RunPod RTX 4090 | r=16, alpha=32, lr=2e-4, all-linear | train 1.92 → 0.64 (8분) | - |
| | | | | | | |
