# Extends the chordedit-vggt image with FLUX.1-schnell runtime deps.
#   sentencepiece : T5-XXL tokenizer
#   accelerate    : low-mem sharded loading of the 12B FLUX transformer
#   protobuf      : T5 tokenizer fallback
# Build: docker build -f Dockerfile.flux -t chordedit-flux .
FROM chordedit-vggt:latest

RUN pip install --no-cache-dir \
    sentencepiece \
    accelerate \
    protobuf

ENV PYTHONUNBUFFERED=1
