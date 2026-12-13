# AI-OLA

Corporate AI platform: data pipelines, model training, inference services, and web UI in a monorepo.

## 📌 Current Status

**Infrastructure ready.**  
CI is being set up. Core services (API, pipelines, UI) will be added in the following weeks.

## 🛠️ Tech Stack (planned)

- **Backend**: Python 3.12, FastAPI, ZenML
- **ML/Data**: Qdrant, Hugging Face, Weights & Biases
- **Frontend**: Vue/React + Vite (TBD)
- **Infrastructure**: Docker Compose, PostgreSQL, Redis, Keycloak
- **Tooling**: uv, ruff, mypy, pytest, pre-commit, GitHub Actions

## 🚀 Quick Start (infrastructure only)

### Requirements

- Docker Desktop (with WSL2 or Hyper-V backend)
- Git Bash (Windows) or any terminal

### Run

```bash
git clone https://github.com/DmitryPirs/ai-ola.git
cd ai-ola/infra
cp .env.example .env
# Edit .env and set a real POSTGRES_PASSWORD
docker compose up -d
docker compose ps
```
