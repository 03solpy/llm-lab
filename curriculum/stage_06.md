# Stage 6: LLMOps — LangChain · LangGraph · LangSmith 운영 & A/B 평가

- **사용 환경**: 로컬 PC RTX 3060 Ti(Ollama) + LangSmith 무료 플랜 (`$0`)
- **핵심 도구**: [chain_and_eval.py](../src/llm_lab/ops/chain_and_eval.py), [02_llmops_langchain_eval.ipynb](../notebooks/02_llmops_langchain_eval.ipynb), `uv run llm-ops`
- **왜 이걸 배우는가**: 실무에서는 *"느낌상 좋아진 것 같다"*로 모델을 배포하지 않습니다. 내가 만든 LoRA 모델을 **LangChain/LangGraph 애플리케이션 파이프라인**에 끼워 넣고, **LangSmith**로 모든 호출·지연시간·실패를 추적하며, **Base vs Tuned A/B 평가 리포트**로 개선 효과를 숫자와 사례로 증명할 수 있어야 진짜 LLMOps 역량이 완성됩니다.

---

## 1. 실험 전 소크라테스 예측 질문

1. 프롬프트 엔지니어링(System Prompt)만으로 해결되는 문제와, 굳이 LoRA 파인튜닝을 해야만 해결되는 문제의 경계는 어디일까?
2. LangChain 단일 체인(`prompt | llm | parser`)과 **LangGraph 상태 그래프(Draft → Critique → Refine / Tool Calling)**는 언제 후자가 필요해질까?
3. 내 모델의 성능을 평가할 때 **학습 데이터에 들어 있던 질문**으로 평가하면 왜 위험하며, 평가셋(`data/eval_prompts.jsonl`)은 어떻게 설계해야 할까?
4. LangSmith 같은 LLMOps 트레이싱 도구가 없을 때 다단계 에이전트/RAG 파이프라인 디버깅이 왜 어려워지는가?

---

## 2. 실습 미션 (최종 캡스톤 완성!)

- **미션 A (LangSmith 연동)**: [smith.langchain.com](https://smith.langchain.com)에서 무료 API 키를 발급받아 `.env`의 `LANGSMITH_API_KEY`에 등록
- **미션 B (A/B 정량·정성 평가)**: 캡스톤 주제에 맞는 미학습 평가 프롬프트 10~20개를 `data/my_eval.jsonl`로 만들고, `uv run llm-ops eval --dataset data/my_eval.jsonl --base-model <원본> --tuned-model my-custom-llm`을 실행해 `outputs/eval_report.md` 생성
- **미션 C (LangGraph 워크플로우 구축)**: [02_llmops_langchain_eval.ipynb](../notebooks/02_llmops_langchain_eval.ipynb)를 확장해 내 모델 기반 2~3노드 워크플로우(예: 초안 생성 → 규칙/형식 검증 → 실패 시 재시도)를 완성하고 LangSmith에서 노드별 실행 시간·입출력 트레이스 확인
- **미션 D (실패 사례 분석 & 2차 개선 루프)**: A/B 리포트에서 내 모델이 틀린 케이스 3개를 뽑아 *"데이터 부족인가, 프롬프트 문제인가, 모델 크기 한계인가"*를 진단

---

## 3. Pass Gate (최종 캡스톤 졸업 기준)

- [ ] `outputs/eval_report.md`에 Base vs Fine-tuned A/B 비교 결과 및 승/패 판정 정리 완료
- [ ] LangSmith 대시보드에서 내 로컬/클라우드 파인튜닝 모델의 LangGraph 실행 트레이스 확인 완료
- [ ] **최종 구술 회고 (튜터와 정리)**: *"오픈웨이트 모델 선정 → 내부 해부 → 데이터 구축 → LoRA 학습 → 병합/양자화 → LangGraph/LangSmith 운영·평가"* 전 과정에서 가장 큰 병목이었던 지점과 다음 프로젝트에서 바꿀 점 3가지 정리
