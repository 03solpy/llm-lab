# llm-lab: 오픈웨이트 LLM 해부·개조·LoRA 워크벤치

Gemma, Inkling 같은 오픈웨이트 모델의 내부 원리를 직접 해부하고, 순수 PyTorch 개조부터 실전 LoRA/QLoRA 학습·병합·서빙까지 **RunPod과 Google Cloud(GCE) 어느 GPU에서나 동일하게** 실행할 수 있는 작업환경입니다.

## 폴더 구조

```text
FineTuning/
├─ pyproject.toml               uv 기반 의존성 (core / train / serve / dev 분리)
├─ .env.example                 HF_TOKEN, WANDB_API_KEY 템플릿 (.env는 Git 제외)
├─ LEARNING_LOG.md              실험 기록장
├─ infra/
│  ├─ bootstrap.sh              RunPod·GCP 공용 1줄 부트스트랩 (uv + 캐시 + 로그인 + GPU 체크)
│  ├─ Dockerfile                재현 가능한 CUDA + PyTorch + uv 이미지
│  ├─ gcp/create_vm.ps1         GCP GPU VM 생성·SSH·중지·삭제 PowerShell 헬퍼
│  └─ runpod/README.md          RunPod & GCP Remote-SSH 연결 가이드
├─ src/llm_lab/
│  ├─ anatomy/inspect_model.py  VRAM 0으로 모델 구조(GQA·MLP·target_modules) 해부 CLI
│  ├─ lora/manual_lora.py       순수 PyTorch LoRALinear 직접 구현 (주입·학습·merge/unmerge)
│  ├─ train/sft_lora.py         YAML 기반 SFT / QLoRA 학습 CLI (W&B + HF Hub Private 자동 백업)
│  ├─ export/merge_lora.py      LoRA 어댑터 병합 & HF Hub 업로드 CLI
│  ├─ ops/chain_and_eval.py     LangChain/LangSmith 트레이싱 & Base vs LoRA A/B 평가 CLI
│  └─ serve/README.md           vLLM 서빙 및 GGUF 변환 → 로컬(RTX 3060 Ti) Ollama 구동 가이드
├─ configs/
│  ├─ sft_colab_t4_qlora.yaml   Colab 무료 T4(15GB, fp16) 전용 QLoRA 설정
│  ├─ sft_gemma_qlora.yaml      Gemma 계열 4-bit QLoRA 설정 (RunPod 4090 / GCP L4 24GB)
│  └─ sft_base_lora.yaml        Base 오픈웨이트 모델 bf16 LoRA 설정 템플릿
├─ notebooks/
│  ├─ 00_colab_t4_launcher.ipynb           Colab 무료 T4 원클릭 실행 런처
│  ├─ 01_model_anatomy_and_manual_lora.ipynb
│  └─ 02_llmops_langchain_eval.ipynb       LangChain · LangGraph · LangSmith LLMOps 실습
├─ data/
│  ├─ sample_sft.jsonl          파이프라인 동작 확인용 5개 샘플 대화 데이터
│  └─ eval_prompts.jsonl        Base vs LoRA A/B 평가용 프롬프트셋
├─ tests/
│  └─ test_manual_lora.py       수동 LoRA 수학적 동치성 및 설정 파싱 테스트
└─ archive/colab-starter/       이전 Colab 스타터 백업 (Git 제외)
```

## 1. 로컬 PC(Windows + RTX 3060 Ti)에서 먼저 시작하기

로컬에서는 코드 수정, 단위 테스트, 모델 Config 해부(VRAM 0), 그리고 학습 완료된 모델의 GGUF 추론을 진행합니다.

```powershell
# 1) 환경 변수 파일 생성 후 HF_TOKEN, WANDB_API_KEY 입력
Copy-Item .env.example .env

# 2) 경량 로컬 환경 동기화 (core + dev + ops)
uv sync --extra dev --extra ops

# 3) 단위 테스트 실행
uv run pytest

# 4) 오픈웨이트 모델 구조 해부 (가중치 다운로드 없이 구조·target_modules·예상 VRAM 확인)
uv run llm-inspect Qwen/Qwen2.5-3B --load-meta

# 5) LLMOps (로컬 Ollama 또는 클라우드 vLLM에 LangChain 체인 연결 & A/B 평가)
uv run llm-ops chat "LoRA에서 B를 0으로 초기화하는 이유?" --model qwen2.5:1.5b
uv run llm-ops eval --base-model qwen2.5:1.5b --tuned-model my-custom-llm
```

## 1.5. 비용 최소화 3단계 GPU 운용 전략

1. **\$0 (Google Colab 무료 T4 15GB)**: [notebooks/00_colab_t4_launcher.ipynb](notebooks/00_colab_t4_launcher.ipynb)와 [configs/sft_colab_t4_qlora.yaml](configs/sft_colab_t4_qlora.yaml)로 1B~4B 모델 해부·데이터 검증·QLoRA 첫 학습을 무료로 돌립니다.
2. **\$0 (로컬 RTX 3060 Ti 8GB)**: 코드 개발, 단위 테스트, GGUF(Q4_K_M) 모델 Ollama 추론, LangChain/LangGraph/LangSmith LLMOps 파이프라인 개발을 로컬에서 합니다.
3. **유료 필요 시에만 (RunPod 4090/A100 또는 GCP Spot L4)**: 7B 이상 모델, 긴 컨텍스트, 대용량 데이터셋 학습만 클라우드 GPU를 짧게 빌려 돌리고 HF Hub Private에 올린 뒤 즉시 인스턴스를 끕니다.

## 2. 원격 GPU(RunPod / GCP)에서 학습·개조하기

자세한 인스턴스 생성 및 VS Code Remote-SSH 연결 방법은 [infra/runpod/README.md](infra/runpod/README.md)를 참고하세요.

```bash
# 1) 원격 GPU 서버에서 부트스트랩 실행 (최초 1회)
cp .env.example .env   # HF_TOKEN, WANDB_API_KEY 입력
bash infra/bootstrap.sh

# 2) 설정/데이터 검증 (dry-run)
uv run llm-train configs/sft_gemma_qlora.yaml --dry-run

# 3) 실제 SFT/QLoRA 학습 실행 (W&B 추적 + HF Hub Private 자동 업로드)
uv run llm-train configs/sft_gemma_qlora.yaml

# 4) 어댑터 병합 (vLLM 또는 GGUF 변환용)
uv run llm-merge \
  --base-model google/gemma-3-4b-it \
  --adapter outputs/gemma3-4b-qlora-demo/final_adapter \
  --output outputs/gemma3-4b-merged
```

## 3. 추천 학습 로드맵

1. **원리 체감**: [notebooks/01_model_anatomy_and_manual_lora.ipynb](notebooks/01_model_anatomy_and_manual_lora.ipynb)를 실행해 오픈웨이트 모델의 GQA/MLP 구조와 순수 PyTorch `LoRALinear`의 `merge()` 동치성을 직접 확인합니다.
2. **오픈웨이트 비교 해부**: `uv run llm-inspect <model_id> --load-meta`로 Gemma, Inkling, Qwen 등 여러 모델의 레이어 구성과 파라미터 비중을 비교합니다.
3. **실전 LoRA 튜닝**: `data/`에 나만의 JSONL 데이터셋을 만들고 `configs/` YAML의 `r`, `alpha`, `target_modules`, `learning_rate`를 하나씩 바꾸며 W&B에서 loss 곡선과 샘플 출력을 비교합니다.
4. **병합 및 로컬 구동**: 완성된 어댑터를 병합해 GGUF(Q4_K_M)로 변환한 뒤 로컬 RTX 3060 Ti(8GB)의 Ollama에서 직접 대화해 봅니다.
