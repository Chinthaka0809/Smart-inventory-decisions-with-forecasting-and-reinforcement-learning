# Runs the whole project (notebooks + simulator) in a container with one command.
# Build:  docker build -t inventory-rl .
# Run:    docker run -p 8888:8888 -v "${PWD}/data:/app/data" inventory-rl
# Then open the http://127.0.0.1:8888/... link printed in the terminal.

FROM python:3.11-slim

# LightGBM needs the OpenMP library
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# install packages first, so Docker can reuse this layer when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--notebook-dir=/app"]
