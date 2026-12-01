FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 && \
    pip install --no-cache-dir transformers==4.57.1 huggingface-hub==0.36.2 tokenizers==0.22.2 numpy==1.26.4 sentencepiece==0.2.1 safetensors==0.6.2
COPY feelody_e5.py feelody_model_index.py hybrid_top1.py ./
ENV FEELODY_ARTIFACTS=/artifacts HF_HOME=/models
ENTRYPOINT ["python", "hybrid_top1.py"]
