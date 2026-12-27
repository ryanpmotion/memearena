FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data/smart_wallets.json ./data/smart_wallets.json
COPY run.py .

ENV DASHBOARD_HOST=0.0.0.0
ENV DASHBOARD_PORT=8080
EXPOSE 8080

CMD ["python", "run.py"]
