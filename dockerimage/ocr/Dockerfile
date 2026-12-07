# OvisOCR3 - llama.cpp multimodal server with CUDA support.
#
# Reuses the same upstream image as the Ministral service. The difference is the
# model plus a vision projector (mmproj), which is loaded at runtime. Pin the
# image by digest via the OCR_LLAMA_CPP_IMAGE build arg when you need a
# reproducible build, because `server-cuda` tracks upstream master and upstream
# support for new architectures can regress between tags.
ARG LLAMA_CPP_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda
FROM ${LLAMA_CPP_IMAGE}

EXPOSE 8080
