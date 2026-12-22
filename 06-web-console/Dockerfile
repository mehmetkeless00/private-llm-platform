# Use the repository root as build context with the adjacent Dockerfile.dockerignore.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /platform/06-web-console
COPY 06-web-console/requirements.lock .
RUN pip install --no-cache-dir --no-deps -r requirements.lock && pip check
COPY 06-web-console/console/ console/
COPY 02-vllm-benchmark/results/summary.csv /platform/02-vllm-benchmark/results/
COPY 03-rag-service/results/retrieval.csv 03-rag-service/results/answers.csv 03-rag-service/results/grounding_phase2_2.json /platform/03-rag-service/results/
COPY 04-fine-tuning/results/summary.csv /platform/04-fine-tuning/results/
RUN python -c 'from console.reports import reports; reports()'
USER 10001
EXPOSE 8088
CMD ["uvicorn", "console.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8088", "--no-access-log", "--no-proxy-headers"]
