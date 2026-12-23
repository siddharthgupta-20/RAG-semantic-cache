#!/usr/bin/env bash
# One-time setup:  ./setup.sh [--skip-models]
# Works on Linux, macOS, and Windows (Git Bash / WSL).
set -euo pipefail
cd "$(dirname "$0")"

OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
MODELS=("${EMBED_MODEL:-nomic-embed-text}" "${LLM_MODEL:-qwen2.5:7b}" "${VLM_MODEL:-qwen2.5vl:7b}")
SKIP_MODELS=false
[[ "${1:-}" == "--skip-models" ]] && SKIP_MODELS=true

step() { echo -e "\n==> $1"; }
ok()   { echo "    ✓ $1"; }
fail() { echo "    ✗ $1"; exit 1; }

port_in_use() { (exec 3<>"/dev/tcp/localhost/$1") 2>/dev/null; }
ollama_up()   { curl -sf "$OLLAMA_URL/api/tags" >/dev/null; }

wait_for() {   # name, cmd...
  local name=$1; shift
  for _ in $(seq 1 45); do
    "$@" >/dev/null 2>&1 && { ok "$name ready"; return; }
    sleep 2
  done
  fail "$name not ready — check: docker compose logs $name"
}

# ---------- 1. prerequisites ----------
step "Checking prerequisites"
PY=$(command -v python3 || command -v python) || fail "Python not found"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3,10))' || fail "Python 3.10+ required"
ok "Python $("$PY" -c 'import platform; print(platform.python_version())')"
command -v docker >/dev/null        || fail "Docker not found — install Docker Desktop"
docker info >/dev/null 2>&1         || fail "Docker not running — start Docker Desktop"
docker compose version >/dev/null 2>&1 || fail "'docker compose' not available"
command -v curl >/dev/null          || fail "curl not found"
ok "Docker + Compose"

# ---------- 2. ollama ----------
step "Ollama"
SERVICES=(postgres redis)
USE_CONTAINER_OLLAMA=false
if ollama_up; then
  ok "Using host Ollama at $OLLAMA_URL"
elif command -v ollama >/dev/null; then
  fail "Ollama installed but not running — run 'ollama serve' and re-run"
else
  USE_CONTAINER_OLLAMA=true
  SERVICES+=(ollama)
  ok "No host Ollama → using Docker container (CPU only)"
fi

# ---------- 3. ports ----------
step "Checking ports"
RUNNING=$(docker compose ps --status running --services 2>/dev/null || true)
port_of() { case $1 in postgres) echo "${PG_PORT:-5433}";; redis) echo 6379;; ollama) echo 11434;; esac; }  # bash 3 (macOS) safe
for svc in "${SERVICES[@]}"; do
  if ! grep -qx "$svc" <<<"$RUNNING" && port_in_use "$(port_of "$svc")"; then
    fail "Port $(port_of "$svc") in use (local $svc?). Stop it or change the port in docker-compose.yml"
  fi
done
ok "Ports free"

# ---------- 4. containers ----------
step "Starting containers: ${SERVICES[*]}"
docker compose up -d "${SERVICES[@]}"
wait_for postgres docker compose exec -T postgres pg_isready -U postgres -d rag
wait_for redis    docker compose exec -T redis redis-cli ping

# ---------- 5. models ----------
step "Ollama models"
if $SKIP_MODELS; then
  ok "Skipped (--skip-models)"
else
  for _ in $(seq 1 15); do ollama_up && break; sleep 2; done
  ollama_up || fail "Ollama not reachable"
  INSTALLED=$(curl -sf "$OLLAMA_URL/api/tags" | grep -o '"name":"[^"]*"' | cut -d'"' -f4 | sed 's/:latest$//')
  for m in "${MODELS[@]}"; do
    if grep -qx "${m%:latest}" <<<"$INSTALLED"; then
      ok "$m already present"
    else
      echo "    ↓ pulling $m (may take a while)..."
      if $USE_CONTAINER_OLLAMA; then
        docker compose exec -T ollama ollama pull "$m"
      else
        ollama pull "$m"
      fi
      ok "$m pulled"
    fi
  done
fi

# ---------- 6. python env ----------
step "Python environment"
[[ -d .venv ]] || { "$PY" -m venv .venv; ok "Created .venv"; }
if [[ -f .venv/Scripts/python.exe ]]; then VPY=.venv/Scripts/python.exe; else VPY=.venv/bin/python; fi
"$VPY" -m pip install -q --upgrade pip
"$VPY" -m pip install -q -r requirements.txt
ok "Dependencies installed"

# ---------- 7. schema ----------
step "Database schema"
"$VPY" -m ingestion.pipeline init-db
ok "Tables + HNSW + BM25 indexes created"

cat <<EOF

All set. Next:
    source .venv/bin/activate      # Git Bash: source .venv/Scripts/activate
    python -m ingestion.pipeline ingest --root "path/to/ai_papers" --dry-run
    python -m ingestion.pipeline ingest --root "path/to/ai_papers"
EOF
