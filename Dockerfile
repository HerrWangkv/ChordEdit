FROM pytorch/pytorch:2.5.0-cuda12.1-cudnn9-runtime

WORKDIR /app

# System deps for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install ChordEdit deps (torch already in base image)
RUN pip install --no-cache-dir \
    torchmetrics==1.8.2 \
    torch-fidelity==0.3.0 \
    numpy==1.26.4 \
    matplotlib \
    seaborn \
    Pillow \
    pyyaml \
    datasets \
    transformers \
    diffusers \
    gradio

# Install VGGT
RUN pip install --no-cache-dir \
    "git+https://github.com/facebookresearch/vggt.git"

# Copy project
COPY . /app

ENV PYTHONUNBUFFERED=1
