FROM python:3.11-slim

RUN apt-get update && apt-get install -y gcc libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY mbc_cert.c linear_cert.c main.py ./
RUN gcc -O3 -frounding-math -fopenmp -shared -fPIC mbc_cert.c -o libmbc.so -lm && \
    gcc -O3 -frounding-math -fopenmp -shared -fPIC linear_cert.c -o liblinear.so -lm

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
