bind = "0.0.0.0:8000"
workers = 4
worker_class = "uvicorn.workers.UvicornWorker"
timeout = 300  # allow long uploads
loglevel = "info"
# Add other options as needed, like accesslog/errorlog if desired
