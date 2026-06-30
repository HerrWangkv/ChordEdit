#!/bin/bash
docker run --gpus all -it --rm \
  -v "$(pwd)":/app \
  chordedit-vggt \
  bash
