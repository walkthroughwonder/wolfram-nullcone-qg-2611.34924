# Archival Reproducibility Container Recipe (Phase 17C — v16.0.0 Grand Finale)
# Null-Cone Algebraic Quantum Gravity in the Wolfram Model
# Author: Edwin Rosero (edwinrosero@gmail.com)
# Note: Provided as an archival Linux container recipe for independent referees.

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PATH="/root/.elan/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      g++ \
      git \
      curl \
      ca-certificates \
      python3 \
      python3-pip \
      python3-numpy \
      python3-scipy \
      python3-matplotlib \
      python3-mpmath \
      python3-networkx \
      python3-sympy \
    && rm -rf /var/lib/apt/lists/*

# Install elan + exact Lean 4.36.0 toolchain matching lean4_proofs/lean-toolchain
RUN curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
      | sh -s -- -y --default-toolchain leanprover/lean4:v4.36.0

WORKDIR /workspace
COPY . /workspace

# Default entrypoint runs fast end-to-end verification (Lean 4 + 9 C++20 compiles + JSON audit)
CMD ["bash", "reproduce_all.sh", "--verify-fast"]
