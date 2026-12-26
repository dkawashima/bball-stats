FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY winprob winprob
COPY models models
USER nobody
EXPOSE 8000
CMD ["uvicorn", "winprob.service:app", "--host", "0.0.0.0", "--port", "8000"]
