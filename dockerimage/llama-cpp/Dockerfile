# llama.cpp server - shared base for every llama.cpp service in compose.yml:
# chat (Ministral), OCR (OvisOCR3) and embeddings (Nomic Embed).
#
# LLAMA_CPP_VERSION is the single pin for all of them. Upstream release tags
# follow `<variant>-vX.Y.Z`; see README.md ("Bumping llama.cpp") before changing it.
ARG LLAMA_CPP_VERSION=v1.2.0
# No default on purpose: each service in compose.yml states whether it runs on
# the GPU (`server-cuda`, CUDA 12) or the CPU (`server`).
ARG LLAMA_CPP_VARIANT
FROM ghcr.io/ggml-org/llama.cpp:${LLAMA_CPP_VARIANT}-${LLAMA_CPP_VERSION}

EXPOSE 8080
