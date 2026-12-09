# Serves the read-only dashboard app. No third-party Python packages needed.
FROM python:3.12-slim
WORKDIR /app
COPY hackwatch/ hackwatch/
RUN useradd -r -u 10001 hw && mkdir /runs && chown hw /runs
USER hw
EXPOSE 8000
ENV HACKWATCH_STEPS=50
# Mount the run logs read-only at /runs. HACKWATCH_TOKEN is required because the server binds 0.0.0.0.
CMD ["sh", "-c", "python -m hackwatch.app --runs /runs --steps ${HACKWATCH_STEPS} --host 0.0.0.0 --port 8000"]
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1
