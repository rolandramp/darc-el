COMPOSE ?= docker compose
SERVICE ?= darc-el-backend
UI_SERVICE ?= darc-el-ui
PYTHON ?= python
# migrate-ocr-renditions: a folder with earlier OCR texts to compare with, as the container sees it.
COMPARE_WITH ?=
LANGFUSE_SERVICES = langfuse-web langfuse-worker langfuse-postgres langfuse-clickhouse langfuse-redis langfuse-minio

.PHONY: help build compose-build docker-build up run down recreate logs shell ui-up ui-logs ui-shell gpu-up gpu-logs gpu-shell embed-up embed-logs embed-shell ollama-up ollama-logs ollama-shell ocr-up ocr-logs ocr-shell strata-up strata-logs strata-shell langfuse-env langfuse-up langfuse-logs langfuse-down migrate-traces migrate-traces-recheck migrate-ocr-renditions migrate-ocr-renditions-apply lint lint-fix format-check test check hooks neo4j-test-up test-neo4j test-stack-up test-stack-down clean

help:
	@echo "Available targets:"
	@echo "  make build        - Build backend Python package with Hatch"
	@echo "  make compose-build - Build services defined in docker-compose.yml"
	@echo "  make docker-build  - Alias for compose-build"
	@echo "  make up            - Start the full Compose stack"
	@echo "  make run           - Start only $(SERVICE) via Compose"
	@echo "  make ui-up         - Start only $(UI_SERVICE) via Compose"
	@echo "  make down          - Stop the Compose stack"
	@echo "  make recreate      - Recreate $(SERVICE) with build"
	@echo "  make logs          - Follow $(SERVICE) logs"
	@echo "  make shell         - Open a shell in $(SERVICE)"
	@echo "  make ui-logs       - Follow $(UI_SERVICE) logs"
	@echo "  make ui-shell      - Open a shell in $(UI_SERVICE)"
	@echo "  make gpu-up        - Start the GPU profile (darc-el-llama-cpp-backend)"
	@echo "  make gpu-logs      - Follow darc-el-llama-cpp-backend logs"
	@echo "  make gpu-shell     - Open a shell in darc-el-llama-cpp-backend"
	@echo "  make embed-up      - Start the CPU embeddings server (nomic-embed-text-v1.5)"
	@echo "  make embed-logs    - Follow darc-el-embed-backend logs"
	@echo "  make embed-shell   - Open a shell in darc-el-embed-backend"
	@echo "  make ollama-up     - Start the legacy Ollama fallback profile"
	@echo "  make ollama-logs   - Follow darc-el-ollama-backend logs"
	@echo "  make ollama-shell  - Open a shell in darc-el-ollama-backend"
	@echo "  make ocr-up        - Start the OCR profile (OvisOCR3 llama.cpp server)"
	@echo "  make ocr-logs      - Follow darc-el-ocr-backend logs"
	@echo "  make ocr-shell     - Open a shell in darc-el-ocr-backend"
	@echo "  make strata-up     - Start the Strata profile (alternative to gpu; never run both)"
	@echo "  make strata-logs   - Follow darc-el-strata-backend logs"
	@echo "  make strata-shell  - Open a shell in darc-el-strata-backend"
	@echo "  make langfuse-env  - Add missing Langfuse secrets and keys to .env (needed before any compose target)"
	@echo "  make langfuse-up   - Start the Langfuse profile (http://localhost:3000)"
	@echo "  make langfuse-logs - Follow langfuse-web and langfuse-worker logs"
	@echo "  make langfuse-down - Stop and remove the Langfuse containers (data volumes are kept)"
	@echo "  make migrate-traces - One-off, in the running $(SERVICE): mark old Analysis Runs traced or not, link their Findings to Langfuse Traces"
	@echo "  make migrate-traces-recheck - migrate-traces, also checking the runs already marked untraced"
	@echo "  make migrate-ocr-renditions - One-off, in the running $(SERVICE): report how the files in extracted/ocr would be split (COMPARE_WITH=/app/extracted/<backup> compares them)"
	@echo "  make migrate-ocr-renditions-apply - migrate-ocr-renditions, writing the files"
	@echo "  make lint          - Run static analysis with Ruff"
	@echo "  make lint-fix      - Run Ruff with auto-fixes"
	@echo "  make format-check  - Ruff format --check on the Python files changed since main"
	@echo "  make test          - Run the backend, UI and scripts test suites"
	@echo "  make check         - lint + format-check + test: run before pushing"
	@echo "  make hooks         - Install the git hooks (Ruff on staged files, no Claude attribution)"
	@echo "  make neo4j-test-up - Start a throwaway Neo4j (compose project darc-el-test) for tests"
	@echo "  make test-neo4j    - Backend tests against a fresh throwaway Neo4j, deleted afterwards"
	@echo "  make test-stack-up - Throwaway Neo4j + backend + UI (:18000, :18081) for checks by hand"
	@echo "  make test-stack-down - Stop the throwaway stack and delete its data"
	@echo "  make clean         - Remove build artifacts and caches (dist, egg-info, __pycache__, ruff/pytest/mypy caches)"

build:
	cd darc-el-backend && hatch build

compose-build:
	$(COMPOSE) build

run:
	$(COMPOSE) up --build $(SERVICE)

shell:
	$(COMPOSE) run --rm $(SERVICE) sh

up:
	$(COMPOSE) up --build

down:
	$(COMPOSE) down

recreate:
	$(COMPOSE) up -d --build --force-recreate $(SERVICE)

logs:
	$(COMPOSE) logs -f $(SERVICE)

ui-up:
	$(COMPOSE) up --build $(UI_SERVICE)

ui-logs:
	$(COMPOSE) logs -f $(UI_SERVICE)

ui-shell:
	$(COMPOSE) run --rm $(UI_SERVICE) sh

gpu-up:
	$(COMPOSE) --profile gpu up --build darc-el-llama-cpp-backend

gpu-logs:
	$(COMPOSE) logs -f darc-el-llama-cpp-backend

gpu-shell:
	$(COMPOSE) --profile gpu run --rm darc-el-llama-cpp-backend sh

embed-up:
	$(COMPOSE) up --build darc-el-embed-backend

embed-logs:
	$(COMPOSE) logs -f darc-el-embed-backend

embed-shell:
	$(COMPOSE) run --rm darc-el-embed-backend sh

ollama-up:
	$(COMPOSE) --profile ollama up --build darc-el-ollama-backend

ollama-logs:
	$(COMPOSE) logs -f darc-el-ollama-backend

ollama-shell:
	$(COMPOSE) --profile ollama run --rm darc-el-ollama-backend sh

ocr-up:
	$(COMPOSE) --profile ocr up --build darc-el-ocr-backend

ocr-logs:
	$(COMPOSE) logs -f darc-el-ocr-backend

ocr-shell:
	$(COMPOSE) --profile ocr run --rm darc-el-ocr-backend sh

strata-up:
	$(COMPOSE) --profile strata up darc-el-strata-backend

strata-logs:
	$(COMPOSE) logs -f darc-el-strata-backend

strata-shell:
	$(COMPOSE) --profile strata exec darc-el-strata-backend sh

langfuse-env:
	$(PYTHON) scripts/langfuse_env.py

langfuse-up:
	$(COMPOSE) --profile langfuse up langfuse-web langfuse-worker

langfuse-logs:
	$(COMPOSE) logs -f langfuse-web langfuse-worker

langfuse-down:
	$(COMPOSE) --profile langfuse rm --stop --force $(LANGFUSE_SERVICES)

# The Analysis store is the compose Neo4j; Langfuse comes from the container's environment.
MIGRATE_TRACES = $(COMPOSE) exec $(SERVICE) python src/analyze_cli.py migrate-traces --neo4j-uri bolt://darc-el-neo4j-kg:7687

migrate-traces:
	$(MIGRATE_TRACES)

migrate-traces-recheck:
	$(MIGRATE_TRACES) --recheck

# Splits the old files in the mounted ./extracted/ocr; Neo4j is only read.
MIGRATE_OCR = $(COMPOSE) exec $(SERVICE) python src/analyze_cli.py migrate-ocr-renditions --neo4j-uri bolt://darc-el-neo4j-kg:7687 --extracted-root /app/extracted --doi-overrides /app/config/doi_overrides.yaml $(if $(COMPARE_WITH),--compare-with "$(COMPARE_WITH)")

migrate-ocr-renditions:
	$(MIGRATE_OCR)

migrate-ocr-renditions-apply:
	$(MIGRATE_OCR) --apply

lint:
	$(PYTHON) scripts/check.py lint

lint-fix:
	uv run --project darc-el-backend ruff check --fix darc-el-backend/src darc-el-backend/tests darc-el-ui scripts

format-check:
	$(PYTHON) scripts/check.py format

test:
	$(PYTHON) scripts/check.py test-backend test-ui test-scripts

check:
	$(PYTHON) scripts/check.py

hooks:
	git config core.hooksPath scripts/hooks

neo4j-test-up:
	$(PYTHON) scripts/test_stack.py neo4j-up

test-neo4j:
	$(PYTHON) scripts/test_stack.py pytest

test-stack-up:
	$(PYTHON) scripts/test_stack.py up

test-stack-down:
	$(PYTHON) scripts/test_stack.py down

docker-build: compose-build

clean:
	rm -rf darc-el-backend/dist darc-el-backend/build darc-el-ui/dist darc-el-ui/build
	find . \( -name .git -o -name .venv -o -name node_modules \) -prune -o \
		\( -type d \( -name __pycache__ -o -name .ruff_cache -o -name .pytest_cache \
		-o -name .mypy_cache -o -name htmlcov -o -name '*.egg-info' \) \
		-o -type f \( -name '*.py[co]' -o -name .coverage \) \) -prune -exec rm -rf {} +
