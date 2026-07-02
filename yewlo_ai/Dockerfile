# --- build stage ---
FROM python:3.11-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# --- runtime stage ---
FROM python:3.11-slim
WORKDIR /app

# create a non-root user — this is the fix for your permission issue
RUN useradd -m appuser
COPY --from=builder /root/.local /home/appuser/.local
COPY . .

RUN mkdir -p /app/data/uploads && chown -R appuser:appuser /app
USER appuser

ENV PATH=/home/appuser/.local/bin:$PATH
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s \
  CMD curl -f http://localhost:8000/ || exit 1
CMD ["streamlit", "run", "app.py", "--server.port=8000", "--server.address=0.0.0.0"]