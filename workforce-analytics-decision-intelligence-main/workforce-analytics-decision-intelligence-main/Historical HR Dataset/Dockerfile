
FROM python:3.11-slim

# Metadata
LABEL maintainer="Tendworks Pvt Ltd"
LABEL description="Workforce Analytics & Decision Intelligence Platform"

# System deps (no interactive prompts)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Install Python dependencies first (layer-cached unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Make entrypoint executable
RUN chmod +x entrypoint.sh

# Change ownership to non-root user
RUN chown -R appuser:appuser /app
USER appuser

# Expose both service ports
EXPOSE 8000 8501

# Default to API mode; override with -e MODE=dashboard or -e MODE=train
ENV MODE=api

ENTRYPOINT ["./entrypoint.sh"]