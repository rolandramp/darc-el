# OvisOCR3 - llama.cpp Docker

Runs [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) as an
OpenAI-compatible multimodal server on top of the upstream llama.cpp CUDA image
(the same base image used by the Ministral service).

OvisOCR3 is a 0.8B Qwen3.5 vision-language model for OCR and document
understanding. llama.cpp loads it as a text model (`qwen35` architecture) plus a
vision projector (`mmproj`, `qwen3vl_merger` projector type).

## Image

The image is a thin wrapper around `ghcr.io/ggml-org/llama.cpp:server-cuda`.
Override the base image at build time to pin a specific build:

```bash
docker build \
  --build-arg LLAMA_CPP_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:<digest> \
  -t darc-el-ocr .
```

## Model

`prithivMLmods/ATH-MaaS-OvisOCR3-GGUF` is used by default because it carries a
single `mmproj` file, so llama.cpp's `--mmproj-auto` resolution is unambiguous.
`mradermacher/OvisOCR3-GGUF` also works but ships two projectors
(`mmproj-Q8_0`, `mmproj-f16`), which requires an explicit `--mmproj` path.

| File | Size |
| --- | --- |
| `OvisOCR3.Q4_K_M.gguf` | ~529 MB |
| `OvisOCR3.mmproj-bf16.gguf` | ~207 MB |

Both are cached in the `darc-el-ocr-models` volume on first start.

## Required flags

| Flag | Why |
| --- | --- |
| `--no-mmproj-offload` | Works around llama.cpp issue #29629: CUDA flash attention produces degraded vision embeddings for Qwen3.5/Qwen3-VL, which changes OCR output on table-heavy pages. Running the 101M vision tower on CPU matches the reference to ~0.2%. |
| `--jinja` | Enables the Qwen3.5 chat template so multimodal placeholders are rendered correctly. |
| `-c 32768` | A dense page can consume up to `--image-max-tokens` image tokens plus a long generation. |
| `--image-min-tokens 1024` | llama.cpp warns that Qwen-VL grounding accuracy degrades below 1024 image tokens. |
| `--image-max-tokens 4096` | Caps the dynamic-resolution image token budget so one page cannot exhaust the context. |

Do not remove `--no-mmproj-offload` as an optimisation. Accuracy measured in
issue #29629 degraded by 3.5% mean relative embedding error and up to 0.64
worst-token cosine with CUDA flash attention enabled.

## Run standalone

```bash
docker run --rm --gpus all -p 8200:8080 \
  -v darc-el-ocr-models:/root/.cache/llama.cpp \
  -e HF_HOME=/root/.cache/llama.cpp \
  darc-el-ocr \
  -hf prithivMLmods/ATH-MaaS-OvisOCR3-GGUF:Q4_K_M \
  --no-mmproj-offload --jinja -c 32768 --image-max-tokens 4096 \
  --port 8080 --host 0.0.0.0
```

Then check readiness:

```bash
curl -f http://localhost:8200/health
```

## Smoke test

The task prompts live in the model repository under `prompts/`. A request that
mirrors the backend's `POST /ocr` call looks like this:

```bash
PROMPT=$(python -c "import json;print(json.dumps(open('prompts/document_markdown.txt').read()))")
IMG=$(base64 -w0 page.png)

curl -s http://localhost:8200/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"ATH-MaaS/OvisOCR3-GGUF:Q4_K_M\",
    \"messages\": [{\"role\":\"user\",\"content\":[
      {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,${IMG}\"}},
      {\"type\":\"text\",\"text\":${PROMPT}}
    ]}],
    \"max_tokens\": 16384,
    \"temperature\": 0,
    \"chat_template_kwargs\": {\"enable_thinking\": false}
  }"
```

`chat_template_kwargs.enable_thinking=false` matches the reference inference
recipe. Leaving thinking enabled makes the model emit reasoning text before the
transcription.
