bind = "0.0.0.0:8006"
# Must stay 1: extraction jobs and their polling state live in the worker process memory,
# so a POST and its GET /extract_attributes/{request_id} polls have to hit the same worker.
workers = 1
worker_class = "uvicorn.workers.UvicornWorker"
timeout = 300  # allow long uploads
loglevel = "info"
# Add other options as needed, like accesslog/errorlog if desired
