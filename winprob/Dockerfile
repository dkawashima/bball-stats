FROM python:3.13-slim
WORKDIR /app
# LightGBM needs the OpenMP runtime, which the slim image lacks
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY winprob winprob
COPY models models
USER nobody
EXPOSE 8000
CMD ["uvicorn", "winprob.service:app", "--host", "0.0.0.0", "--port", "8000"]
