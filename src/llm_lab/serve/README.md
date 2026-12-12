# 모델 서빙 & 로컬(RTX 3060 Ti 8GB) 구동 가이드

학습한 LoRA 어댑터를 실제 대화·API로 테스트하는 두 가지 경로입니다.

## 1. 클라우드 GPU에서 vLLM으로 바로 서빙 (어댑터 병합 없이 가능)

`bash infra/bootstrap.sh --with-serve`로 vLLM을 설치한 뒤 실행합니다.

```bash
uv run vllm serve google/gemma-3-4b-it \
  --enable-lora \
  --lora-modules my-adapter=outputs/gemma3-4b-qlora-demo/final_adapter \
  --port 8000
```

호출 테스트 (OpenAI 호환 API):
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-adapter",
    "messages": [{"role": "user", "content": "안녕! 너의 역할을 소개해 줘."}]
  }'
```

## 2. 병합 후 GGUF 변환 → 로컬 PC(RTX 3060 Ti 8GB)에서 Ollama로 구동

1. **클라우드에서 LoRA 병합**
   ```bash
   uv run llm-merge \
     --base-model google/gemma-3-4b-it \
     --adapter outputs/gemma3-4b-qlora-demo/final_adapter \
     --output outputs/gemma3-4b-merged
   ```

2. **GGUF 변환 & Q4_K_M 양자화 (llama.cpp)**
   ```bash
   git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
   python /tmp/llama.cpp/convert_hf_to_gguf.py outputs/gemma3-4b-merged \
     --outfile outputs/my-model-f16.gguf --outtype f16
   # llama-quantize로 4비트 양자화 (4B 모델 기준 약 2.5~3GB -> 3060 Ti 8GB에서 여유롭게 구동)
   ```

3. **로컬 PC에서 Ollama로 실행**
   `Modelfile`을 만들고 등록합니다:
   ```dockerfile
   FROM ./my-model-q4_k_m.gguf
   PARAMETER temperature 0.7
   ```
   ```powershell
   ollama create my-custom-llm -f Modelfile
   ollama run my-custom-llm
   ```
