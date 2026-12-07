# Nomic Embed - llama.cpp embeddings server (CPU).
#
# Thin wrapper around the upstream CPU image. This model is a 137M-parameter
# BERT encoder, so it runs comfortably on CPU and avoids competing with the
# Ministral/OCR servers for the GPU's already-tight VRAM. Pin the image by
# digest via the EMBED_LLAMA_CPP_IMAGE build arg when you need a reproducible
# build.
ARG LLAMA_CPP_IMAGE=ghcr.io/ggml-org/llama.cpp:server
FROM ${LLAMA_CPP_IMAGE}

EXPOSE 8080
