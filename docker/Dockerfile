# Image for the Docker executor. Build:  docker build -t research-agent-worker -f docker/Dockerfile .
# Then set in project.yaml:  execution: {executor: docker, docker_image: research-agent-worker}
# Add your project's own dependencies (torch, etc.) below. The platform source is mounted read-only at run time.
FROM python:3.12-slim
RUN pip install --no-cache-dir "numpy>=1.26" "pydantic>=2.7" "scikit-learn>=1.4" \
    && useradd --create-home --uid 1000 worker
USER worker
WORKDIR /workspace/run
