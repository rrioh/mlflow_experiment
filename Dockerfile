FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y vim

COPY . .
RUN pip install --no-cache-dir -r requirements.txt

CMD ["tail", "-f", "/dev/null"]
