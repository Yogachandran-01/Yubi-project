FROM python:3.12.8-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# End-to-end on the sample data: demo, QuantLib validation, demand elasticity, throughput benchmark
CMD ["sh", "-c", "python -m bondengine demo && python -m bondengine validate && python -m bondengine demand && python -m bondengine bench"]
