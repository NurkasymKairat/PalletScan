# Deployment (Docker)

Two containers: `backend` (FastAPI + YOLO on CPU) and `frontend` (nginx with the built React
app; it forwards `/api/` to the backend). No port is published on the host. The server's own
reverse proxy must be attached to the Docker network named in `PROXY_NETWORK` and forward
the site's hostname to `frontend:80` (container name `palletscan-frontend-1`).

Images are built by GitHub Actions (`.github/workflows/docker.yml`, on `main` or started by
hand) and pushed to `ghcr.io`, so nothing is built on the server.

## Steps on the server

```bash
mkdir -p /opt/palletscan/models && cd /opt/palletscan
# copy deploy/docker-compose.yml and deploy/.env.example here; rename the latter to .env
# copy the weights: models/pallet.pt and models/pallet.json (not in the repository)
docker compose pull
docker compose up -d
docker compose exec backend python -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8000/api/health').read().decode())"
```

Caddy example (the proxy must be in the same network):

```
pallets.example.com {
    reverse_proxy palletscan-frontend-1:80
    request_body {
        max_size 85MB
    }
}
```

## Limits

The backend is limited to 1 CPU and 1.5 GB of memory without swap, with a low CPU weight
and `oom_score_adj: 500`, because the server is shared with another project. Without the
weights file the backend starts with the mock detector: check `detector` in `/api/health`.

The LLM key lives only in `.env` on the server. Without it listings are read by the offline
extractor.

Measured on the development machine (CPU, one thread, model at 1024 px): the backend
holds about 0.6 GB idle, 0.95 GB while counting ordinary phone photos and 1.3 GB on four
48 MP photos in one request (1.75 GB before large photos were shrunk for the model and
the allocator settings in the Dockerfile were added). A bigger model needs more: measure
again after changing the weights.
