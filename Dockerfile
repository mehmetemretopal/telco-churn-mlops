FROM python:3.11-slim
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Kayitli model src.features.preprocess.clean fonksiyonuna referans verdigi icin src gerekli
COPY src ./src

EXPOSE 8000
CMD [ "uvicorn" ,"src.api.main:app","--host", "0.0.0.0", "--port","8000"]