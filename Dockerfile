# ---------- Dockerfile ----------
# Use lightweight official Python image
FROM python:3.11-slim



# Set working directory inside container
WORKDIR /app

# System dependencies for Postgres client and building Python packages
RUN apt-get update && apt-get install -y \
    libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first
COPY requirements.txt .
COPY setup.py .

# Install Python dependencies
RUN pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install griffe==0.27.0



# Install system dependencies required by Prophet, psycopg2, etc.
RUN apt-get update && apt-get install -y \
  build-essential \
  python3-dev \
  libpq-dev \
  git \
  && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY src ./src
COPY flows ./flows
COPY models ./models
COPY data ./data

RUN pip install -e .

# Set environment variable for Python path (so you can import from src)
ENV PYTHONPATH=/app

#Expose app Port
EXPOSE 8501

# Default command (can be overridden by docker-compose)
CMD ["python","-m","flows.main_flow"]
