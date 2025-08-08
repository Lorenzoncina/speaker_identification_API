# Base image
FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04

# Working directory
WORKDIR /app

# Copy project files
ADD . /app

# Expose the port your app will run on
EXPOSE 8000

# Install Python and pip
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    ffmpeg \
    libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

# Upgrade pip and install Python dependencies from requirements.txt
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir -r requirements.txt

# Start Gunicorn server using an external config file
CMD ["gunicorn", "--config", "gunicorn_conf.py", "endpoints:app"]
