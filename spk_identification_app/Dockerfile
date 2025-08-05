# Base image
FROM python:3.12.3-slim

# Working directory
WORKDIR /app

# Copy project files
ADD . /app

# Expose the port your app will run on
EXPOSE 8000

# Install dependencies
RUN apt-get update && apt-get install -y ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Start Gunicorn server using an external config file
CMD ["gunicorn", "--config", "gunicorn_conf.py", "spk_identification_app.endpoints:app"]
