# NeuroVQE 2.0 - PRX Quantum Artifact Evaluation Environment
# Build: docker build -t neurovqe2 .
# Run:   docker run --rm -v $(pwd)/results:/app/neurovqe2/results neurovqe2

FROM python:3.10-slim

# System dependencies for PySCF, OpenFermion, and compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    gfortran \
    libopenblas-dev \
    liblapack-dev \
    libhdf5-dev \
    pkg-config \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY neurovqe2/requirements.txt /app/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy the entire repository
COPY . /app/

# Set Python path
ENV PYTHONPATH=/app

# Default command runs the smoke test
CMD ["python", "-m", "neurovqe2.experiment", "--quick"]

# Labels for artifact evaluation
LABEL org.opencontainers.image.title="NeuroVQE 2.0"
LABEL org.opencontainers.image.description="Leakage-controlled neural architecture search for VQE"
LABEL org.opencontainers.image.url="https://github.com/sarfaraj8927/NuroVQE"
LABEL org.opencontainers.image.source="https://github.com/sarfaraj8927/NuroVQE"
LABEL org.opencontainers.image.licenses="MIT"