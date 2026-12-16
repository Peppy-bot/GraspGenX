# syntax=docker/dockerfile:1.21@sha256:27f9262d43452075f3c410287a2c43f5ef1bf7ec2bb06e8c9eeb1b8d453087bc

# The container image of the grasp service. It holds the model files and
# needs no network at start. Build it from the repository root, after
# `git lfs pull`:
#
#     docker build -f grasp_service/Dockerfile -t graspgenx-grasp-service .
#
# grasp_service/README.md ("Container image") tells how to run it.

# The CUDA version of the base image is the CUDA version of the locked torch
# build (cu130): the NVIDIA driver 580 runs it with no forward compatibility
# packages. The `base` flavour holds only the CUDA runtime library (cudart),
# because torch brings its own CUDA libraries in its Python packages. The
# `runtime` flavour adds CUDA libraries that torch does not use
# (grasp_service/README.md, "Build").
ARG CUDA_IMAGE=nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1

FROM ${UV_IMAGE} AS uv

# The checkpoints and the gripper descriptions, at fixed commits, with no
# .git folder.
FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18 AS models
ARG CHECKPOINTS_URL=https://huggingface.co/adithyamurali/GraspGenXModel
ARG CHECKPOINTS_COMMIT=7c834043c11a11417e31d6d5ea9355801e40a2c1
ARG GRIPPER_DESCRIPTIONS_URL=https://huggingface.co/datasets/adithyamurali/gripper_descriptions
ARG GRIPPER_DESCRIPTIONS_COMMIT=19a03c00d19aeaf052d0f6801f0041982d676e8a
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git git-lfs \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,source=grasp_service/check_lfs_pointers.sh,target=/usr/local/bin/check_lfs_pointers.sh <<'EOF'
set -eu
fetch() {
    GIT_LFS_SKIP_SMUDGE=1 git clone --quiet --no-checkout "$1" "$3"
    git -C "$3" checkout --quiet --detach "$2"
    git -C "$3" lfs pull
    rm -rf "$3/.git"
}
fetch "$CHECKPOINTS_URL" "$CHECKPOINTS_COMMIT" /models/graspgenx_checkpoints
fetch "$GRIPPER_DESCRIPTIONS_URL" "$GRIPPER_DESCRIPTIONS_COMMIT" /models/gripper_descriptions
sh /usr/local/bin/check_lfs_pointers.sh /models
test -d /models/graspgenx_checkpoints/release/gen
test -d /models/graspgenx_checkpoints/release/dis
test -d /models/gripper_descriptions/gripper_descriptions/assets/x_grippers
EOF

# The CUDA image with Python 3.12 of Ubuntu 24.04 and the user of the service.
FROM ${CUDA_IMAGE} AS python
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3.12 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home-dir /nonexistent --no-create-home grasp
ENV UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/bin/python3.12

# The wheel of the graspgenx package.
FROM python AS wheel
COPY pyproject.toml README.md /src/
COPY graspgenx /src/graspgenx
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    uv build --wheel --out-dir /dist /src

# The gripper assets of the repository, checked for LFS pointers.
FROM python AS assets
COPY assets/proc_grippers /app/assets/proc_grippers
RUN --mount=type=bind,source=grasp_service/check_lfs_pointers.sh,target=/usr/local/bin/check_lfs_pointers.sh \
    sh /usr/local/bin/check_lfs_pointers.sh /app/assets

FROM python
# TORCH_DISABLE_NATIVE_JIT: without it, torch sends some eager operations
# (an outer product `bmm` of the model, for one) to Triton kernels that it
# compiles at run time, with a C compiler and a writable cache that the image
# does not have. With it, these operations run the CUDA libraries of torch.
# TORCH_DISABLE_NATIVE_JIT is a variable of a private torch module
# (torch/_native), checked for torch 2.14.1; check it again when torch moves.
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TORCH_DISABLE_NATIVE_JIT=1 \
    GRASPGENX_CHECKPOINT_DIR=/models/graspgenx_checkpoints \
    GRASPGENX_GRIPPER_CFG_DIR=/models/gripper_descriptions

# The layers that change least come first, so that a change of the service
# code fetches no model file and installs no package again.
COPY --from=models /models /models
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,source=grasp_service/requirements-image.txt,target=/tmp/requirements-image.txt \
    --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv \
    && uv pip sync --python /opt/venv/bin/python --torch-backend cu130 \
        --require-hashes --link-mode copy --compile-bytecode /tmp/requirements-image.txt
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=from=wheel,source=/dist,target=/dist \
    uv pip install --python /opt/venv/bin/python --no-deps --no-cache --compile-bytecode /dist/*.whl
COPY --from=assets /app/assets /app/assets
COPY --exclude=Dockerfile --exclude=requirements-image.txt --exclude=check_lfs_pointers.sh \
    grasp_service /app/grasp_service
RUN python -m compileall -q /app/grasp_service

WORKDIR /app
USER grasp
EXPOSE 8600
CMD ["python", "-m", "grasp_service", "--config", "/models/graspgenx_checkpoints/release", "--assets-dir", "assets"]
