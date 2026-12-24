# FireVision: one image, two services (API and command-centre UI). CPU build; for GPU use a pytorch/pytorch CUDA base.
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app/src:/app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-service.txt ./
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt -r requirements-service.txt
COPY . .
# pre-download backbone weights so containers start offline
RUN python -c "from firevision.models import make_backbone; [make_backbone(b) for b in ('convnext_tiny','dinov2_vits14')]"
RUN useradd -m fv && mkdir -p /app/data && chown -R fv /app/data
USER fv
EXPOSE 8000 8501
HEALTHCHECK CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health') if __import__('os').environ.get('SERVICE','api')=='api' else None" || exit 1
CMD ["uvicorn", "firevision.service.api:app", "--host", "0.0.0.0", "--port", "8000"]
