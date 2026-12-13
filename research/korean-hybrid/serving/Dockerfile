FROM python:3.12-slim
ARG TORCH_BUILD=cpu
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf FEEL_HOST=0.0.0.0 FEEL_MODE=hybrid
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd --uid 12001 --create-home feelody
COPY requirements.txt hybrid.txt ./
RUN python -m pip install --no-cache-dir -r hybrid.txt && python -m pip install --no-cache-dir torch==2.9.0 --index-url https://download.pytorch.org/whl/${TORCH_BUILD} && python -m pip check
COPY engine.py encoder.py lexical.py server.py run.py checksums.txt ./
COPY static/ static/
USER 12001:12001
EXPOSE 8787
HEALTHCHECK --start-period=300s --interval=15s --timeout=4s --retries=3 CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8787/health/ready',timeout=3)"
CMD ["python","run.py"]
