# Deployment Guide - Multimodal RAG System

This guide covers different deployment scenarios for the Multimodal RAG System.

## Table of Contents
1. [Local Development](#local-development)
2. [Production Deployment](#production-deployment)
3. [Docker Deployment](#docker-deployment)
4. [Cloud Deployment](#cloud-deployment)
5. [Performance Optimization](#performance-optimization)

---

## Local Development

### Quick Start
```bash
# 1. Run setup script
bash setup.sh

# 2. Activate virtual environment
source venv/bin/activate

# 3. Try examples
python examples.py

# 4. Start development server
python api_server.py
```

### Manual Setup
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create data directories
mkdir -p data/uploads data/vector_db

# Run the system
python examples.py
```

---

## Production Deployment

### Using Gunicorn (Recommended)

1. Install Gunicorn:
```bash
pip install gunicorn
```

2. Create `gunicorn_config.py`:
```python
import multiprocessing

# Server socket
bind = "0.0.0.0:8000"
backlog = 2048

# Worker processes
workers = multiprocessing.cpu_count() * 2 + 1
worker_class = 'uvicorn.workers.UvicornWorker'
worker_connections = 1000
timeout = 300
keepalive = 2

# Logging
accesslog = 'logs/access.log'
errorlog = 'logs/error.log'
loglevel = 'info'

# Process naming
proc_name = 'multimodal-rag'

# Server mechanics
daemon = False
pidfile = 'rag.pid'
```

3. Start the server:
```bash
mkdir -p logs
gunicorn api_server:app -c gunicorn_config.py
```

### Using Systemd Service

Create `/etc/systemd/system/multimodal-rag.service`:

```ini
[Unit]
Description=Multimodal RAG System
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/multimodal-rag
Environment="PATH=/path/to/multimodal-rag/venv/bin"
ExecStart=/path/to/multimodal-rag/venv/bin/gunicorn api_server:app -c gunicorn_config.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable multimodal-rag
sudo systemctl start multimodal-rag
sudo systemctl status multimodal-rag
```

### Nginx Reverse Proxy

Create `/etc/nginx/sites-available/multimodal-rag`:

```nginx
server {
    listen 80;
    server_name your-domain.com;

    client_max_body_size 100M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # Timeouts
        proxy_connect_timeout 300s;
        proxy_send_timeout 300s;
        proxy_read_timeout 300s;
    }
}
```

Enable the site:
```bash
sudo ln -s /etc/nginx/sites-available/multimodal-rag /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

---

## Docker Deployment

### Build and Run

```bash
# Build image
docker build -t multimodal-rag .

# Run container
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  --name rag-system \
  multimodal-rag

# Check logs
docker logs -f rag-system
```

### Docker Compose

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down

# Rebuild
docker-compose up -d --build
```

### Docker with GPU Support

Modify `docker-compose.yml`:

```yaml
version: '3.8'

services:
  rag-system:
    build: .
    container_name: multimodal-rag
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

---

## Cloud Deployment

### AWS EC2

1. **Launch Instance**:
   - AMI: Ubuntu 22.04
   - Instance Type: t3.xlarge or better (GPU: g4dn.xlarge)
   - Storage: 50GB+ SSD

2. **Setup**:
```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install dependencies
sudo apt install python3-pip python3-venv git -y

# Clone repository
git clone <your-repo>
cd multimodal-rag

# Run setup
bash setup.sh

# Configure firewall
sudo ufw allow 8000
sudo ufw enable
```

3. **Use Systemd** (see above)

### Google Cloud Platform

Similar to AWS, use:
- Compute Engine: n1-standard-4
- GPU: NVIDIA T4 (optional)
- Disk: 50GB SSD

### Azure

- Virtual Machine: Standard_D4s_v3
- OS: Ubuntu 22.04
- GPU: NC6 (optional)

### Heroku

Not recommended due to:
- Model download size limits
- Memory constraints
- Storage limitations

### DigitalOcean

Use Droplet:
- Size: 8GB RAM / 4 vCPUs
- OS: Ubuntu 22.04
- Volume: 50GB SSD

---

## Performance Optimization

### 1. Use GPU Acceleration

Ensure CUDA is installed:
```bash
# Check CUDA
python3 -c "import torch; print(torch.cuda.is_available())"
```

### 2. Optimize Batch Processing

In `config.py`:
```python
# Increase batch size for indexing
BATCH_SIZE = 32

# Use more workers
NUM_WORKERS = 4
```

### 3. Enable Model Caching

```python
# In embeddings.py
import torch
torch.set_num_threads(4)  # CPU threads
```

### 4. Use Connection Pooling

For high-traffic scenarios, use connection pooling with Redis:

```bash
pip install redis
```

Add to `api_server.py`:
```python
import redis

redis_client = redis.Redis(
    host='localhost',
    port=6379,
    db=0,
    decode_responses=True
)
```

### 5. Implement Caching

Use Redis or Memcached for query results:

```python
@app.post("/search")
async def search(request: SearchRequest):
    cache_key = f"search:{hash(request.query)}"
    
    # Check cache
    cached = redis_client.get(cache_key)
    if cached:
        return json.loads(cached)
    
    # Compute
    results = rag.search(...)
    
    # Cache results (5 minutes)
    redis_client.setex(cache_key, 300, json.dumps(results))
    
    return results
```

### 6. Database Optimization

For ChromaDB:
```python
# Use faster distance metric
collection = client.create_collection(
    name="documents",
    metadata={"hnsw:space": "ip"}  # Inner product (faster than cosine)
)
```

### 7. Load Balancing

Use multiple instances behind a load balancer:

```
Internet → Load Balancer → [RAG Instance 1]
                        → [RAG Instance 2]
                        → [RAG Instance 3]
```

### 8. Monitoring

Add Prometheus metrics:

```bash
pip install prometheus-client
```

```python
from prometheus_client import Counter, Histogram
import time

search_requests = Counter('search_requests_total', 'Total search requests')
search_duration = Histogram('search_duration_seconds', 'Search duration')

@app.post("/search")
async def search(request: SearchRequest):
    search_requests.inc()
    
    with search_duration.time():
        results = rag.search(...)
    
    return results
```

---

## Security Considerations

### 1. API Authentication

Add API key authentication:

```python
from fastapi import Security, HTTPException
from fastapi.security import APIKeyHeader

API_KEY = "your-secret-key"
api_key_header = APIKeyHeader(name="X-API-Key")

def get_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API Key")
    return api_key

@app.post("/search", dependencies=[Security(get_api_key)])
async def search(...):
    ...
```

### 2. Rate Limiting

```bash
pip install slowapi
```

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/search")
@limiter.limit("10/minute")
async def search(...):
    ...
```

### 3. HTTPS

Use Let's Encrypt with Nginx:

```bash
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d your-domain.com
```

---

## Troubleshooting

### High Memory Usage
- Reduce batch size
- Use smaller models
- Implement pagination

### Slow Indexing
- Use GPU
- Increase workers
- Process files in parallel

### ChromaDB Errors
- Reset database: `python cli.py reset --confirm`
- Check disk space
- Verify permissions

---

## Maintenance

### Backup

```bash
# Backup vector database
tar -czf backup-$(date +%Y%m%d).tar.gz data/vector_db/

# Backup to S3
aws s3 cp backup-$(date +%Y%m%d).tar.gz s3://your-bucket/backups/
```

### Updates

```bash
# Pull latest code
git pull

# Update dependencies
pip install -r requirements.txt --upgrade

# Restart service
sudo systemctl restart multimodal-rag
```

### Monitoring

```bash
# Check service status
systemctl status multimodal-rag

# View logs
journalctl -u multimodal-rag -f

# Check resource usage
htop
nvidia-smi  # for GPU
```

---

For more help, see README.md or open an issue on GitHub.
