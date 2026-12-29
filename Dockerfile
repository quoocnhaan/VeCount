FROM python:3.13.1-slim-bookworm

# ffmpeg writes the H.264 videos; OpenCV needs the other two.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py track.py ./
RUN useradd --create-home app && install -d -o app /app/outputs
USER app

# Download the weights now, so that the container needs no internet when it runs.
RUN python -c "from track import weights_path; weights_path()"

ENV APP_HOST=0.0.0.0 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["python", "app.py"]
