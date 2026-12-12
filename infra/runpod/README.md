# RunPod & GCP 원격 GPU 연결 가이드

RunPod과 Google Cloud(GCE) 어느 쪽에서 GPU를 빌리든 **동일한 부트스트랩(`infra/bootstrap.sh`)**으로 환경을 띄울 수 있습니다.

## 1. RunPod에서 띄우기

1. **추천 GPU 스펙**
   - 4B~9B QLoRA / LoRA 학습·해부: `RTX 4090 (24GB)` 또는 `L40S (48GB)`
   - 12B~27B 학습 또는 Full bf16 LoRA: `A100 80GB` 또는 `H100 80GB`
2. **템플릿**: `RunPod PyTorch 2.4+` (CUDA 12.4)
3. **영구 볼륨(선택)**: Network Volume(50~100GB)을 `/workspace`에 마운트하면 모델 캐시(`HF_HOME=/workspace/.cache/huggingface`)가 유지되어 다음 Pod에서 모델을 다시 받지 않아도 됩니다.
4. **VS Code Remote-SSH 연결**
   - RunPod 콘솔 → Pod → `Connect` → `SSH over exposed TCP` 명령 복사
   - 로컬 `~/.ssh/config`에 호스트 등록 후 VS Code `Remote-SSH: Connect to Host`로 접속
5. **환경 초기화 (최초 1회)**
   ```bash
   cd /workspace
   git clone <YOUR_GIT_REPO_URL> llm-lab
   cd llm-lab
   cp .env.example .env   # HF_TOKEN, WANDB_API_KEY 입력
   bash infra/bootstrap.sh
   ```
6. **비용 주의**: 작업이 끝나면 반드시 Pod을 **Stop** (또는 Network Volume만 남기고 **Terminate**)하세요.

## 2. Google Cloud(GCE)에서 띄우기

로컬에 이미 `gcloud` CLI가 설치되어 있으므로 아래 PowerShell 스크립트로 바로 생성·중지할 수 있습니다.

```powershell
# 최초 1회 로그인 및 프로젝트 확인
gcloud auth login

# Spot L4 (24GB) VM 생성
.\infra\gcp\create_vm.ps1 -Action create -ProjectId <YOUR_PROJECT_ID> -Zone us-central1-a -Spot

# VS Code Remote-SSH용 ~/.ssh/config 자동 등록
.\infra\gcp\create_vm.ps1 -Action ssh-config -ProjectId <YOUR_PROJECT_ID> -Zone us-central1-a

# 작업 종료 시 중지(GPU 과금 중단) 또는 삭제
.\infra\gcp\create_vm.ps1 -Action stop -ProjectId <YOUR_PROJECT_ID> -Zone us-central1-a
```

VM에 접속한 뒤에는 RunPod과 완전히 똑같이 실행합니다:
```bash
git clone <YOUR_GIT_REPO_URL> llm-lab
cd llm-lab
cp .env.example .env
bash infra/bootstrap.sh
```
