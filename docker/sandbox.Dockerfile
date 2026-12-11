# Minimal image used to execute untrusted repository tests.
FROM python:3.12-slim
RUN pip install --no-cache-dir pytest==8.3.3 && useradd -u 65534 -M nobody2 || true
WORKDIR /work
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
CMD ["python", "-m", "pytest", "-q"]
