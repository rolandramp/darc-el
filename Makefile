COMPOSE ?= docker compose
SERVICE ?= darc-el-backend
UI_SERVICE ?= darc-el-ui
VERSION ?=
PROMPTS_ZIP ?=
GROUND_TRUTH_FILE ?=
GROUND_TRUTH_REPLACE ?=
# scripts/ needs only the standard library: uv supplies the Python (.python-version), no project.
RUN_SCRIPT = uv run --no-project python
LANGFUSE_SERVICES = langfuse-web langfuse-worker langfuse-postgres langfuse-clickhouse langfuse-redis langfuse-minio

.PHONY: help venv build compose-build docker-build up run down recreate logs shell ui-up ui-logs ui-shell gpu-up gpu-logs gpu-shell embed-up embed-logs embed-shell ollama-up ollama-logs ollama-shell ocr-up ocr-logs ocr-shell strata-up strata-logs strata-shell env langfuse-env langfuse-up langfuse-logs langfuse-upgrade langfuse-down lint lint-fix format-check types test test-ui-browser check hooks neo4j-test-up test-neo4j test-stack-up test-stack-down prompts-export prompts-import ground-truth-import clean release

help:
	@echo "Available targets:"
	@echo "  make venv         - Create or update the .venv of the backend and the UI with uv"
	@echo "  make build        - Build backend Python package with uv"
	@echo "  make compose-build - Build services defined in compose.yml"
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
	@echo "  make env           - Fill in the generated secrets missing from .env (needed once before any compose target)"
	@echo "  make langfuse-env  - Alias for env"
	@echo "  make langfuse-up   - Start the Langfuse profile (http://localhost:3000)"
	@echo "  make langfuse-logs - Follow langfuse-web and langfuse-worker logs"
	@echo "  make langfuse-upgrade - Pull the newest langfuse-web and langfuse-worker images and restart both on them (data volumes are kept)"
	@echo "  make langfuse-down - Stop and remove the Langfuse containers (data volumes are kept)"
	@echo "  make lint          - Run static analysis with Ruff"
	@echo "  make lint-fix      - Run Ruff with auto-fixes"
	@echo "  make format-check  - Ruff format --check on the Python files changed since main"
	@echo "  make types         - Type check the backend, the UI and scripts/ with ty"
	@echo "  make test          - Run the backend, UI and scripts test suites"
	@echo "  make test-ui-browser - Analysis and document tables, loaded cards and the PDF beside the Ground Truth or a Rendition in headless Chrome (needs Node 22+ and Chrome; not in check)"
	@echo "  make check         - lint + format-check + types + test: run before pushing"
	@echo "  make hooks         - Install the git hooks (Ruff on staged files, ty, no Claude attribution)"
	@echo "  make neo4j-test-up - Start a throwaway Neo4j (compose project darc-el-test) for tests"
	@echo "  make test-neo4j    - Backend tests against a fresh throwaway Neo4j, deleted afterwards"
	@echo "  make test-stack-up - Throwaway Neo4j + backend + UI (:18000, :18081) for checks by hand"
	@echo "  make test-stack-down - Stop the throwaway stack and delete its data"
	@echo "  make prompts-export - Write the prompt history to config/prompts/prompt-sets.zip (PROMPTS_ZIP=path for another file)"
	@echo "  make prompts-import - Add the prompt history in that file to Neo4j (PROMPTS_ZIP=path for another file)"
	@echo "  make ground-truth-import - Add the Documents of GROUND_TRUTH_FILE=path to the Ground Truth in Neo4j (GROUND_TRUTH_REPLACE=1 overwrites conflicting ones)"
	@echo "  make clean         - Remove build artifacts, caches and both .venv folders (dist, egg-info, __pycache__, ruff/pytest/mypy caches)"
	@echo "  make release       - Set version (VERSION=x.y.z), commit, tag and push the release"

venv:
	uv sync --project darc-el-backend
	uv sync --project darc-el-ui
# .vscode/settings.json names the UI's packages by their Windows path (`ty.configuration`).
ifneq ($(OS),Windows_NT)
	mkdir -p darc-el-ui/.venv/Lib
	ln -sfn "$$(realpath darc-el-ui/.venv/lib/python3.*/site-packages)" darc-el-ui/.venv/Lib/site-packages
endif

build:
	cd darc-el-backend && uv build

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

env langfuse-env:
	$(RUN_SCRIPT) scripts/fill_env.py

langfuse-up:
	$(COMPOSE) --profile langfuse up langfuse-web langfuse-worker

langfuse-logs:
	$(COMPOSE) logs -f langfuse-web langfuse-worker

langfuse-upgrade:
	$(COMPOSE) --profile langfuse pull langfuse-web langfuse-worker
	$(COMPOSE) --profile langfuse up -d langfuse-web langfuse-worker

langfuse-down:
	$(COMPOSE) --profile langfuse rm --stop --force $(LANGFUSE_SERVICES)

lint:
	$(RUN_SCRIPT) scripts/check.py lint

lint-fix:
	uv run --project darc-el-backend ruff check --fix darc-el-backend/src darc-el-backend/tests darc-el-ui scripts

format-check:
	$(RUN_SCRIPT) scripts/check.py format

types:
	$(RUN_SCRIPT) scripts/check.py types

test:
	$(RUN_SCRIPT) scripts/check.py test-backend test-ui test-scripts

test-ui-browser:
	$(RUN_SCRIPT) scripts/check.py test-ui-browser

check:
	$(RUN_SCRIPT) scripts/check.py

hooks:
	git config core.hooksPath scripts/hooks

neo4j-test-up:
	$(RUN_SCRIPT) scripts/test_stack.py neo4j-up

test-neo4j:
	$(RUN_SCRIPT) scripts/test_stack.py pytest

test-stack-up:
	$(RUN_SCRIPT) scripts/test_stack.py up

test-stack-down:
	$(RUN_SCRIPT) scripts/test_stack.py down

# Without PROMPTS_ZIP the CLI uses its own default, config/prompts/prompt-sets.zip.
prompts-export prompts-import:
	uv run --project darc-el-backend python darc-el-backend/src/analyze_cli.py $@ $(if $(PROMPTS_ZIP),--file "$(PROMPTS_ZIP)")

ground-truth-import:
	uv run --project darc-el-backend python darc-el-backend/src/analyze_cli.py $@ $(if $(GROUND_TRUTH_FILE),--file "$(GROUND_TRUTH_FILE)") $(if $(filter 1,$(GROUND_TRUTH_REPLACE)),--replace)

release:
	@if [ -z "$(VERSION)" ]; then \
		echo "Usage: make release VERSION=x.y.z" >&2; \
		exit 2; \
	fi
	bash perform_release.sh "$(VERSION)"

docker-build: compose-build

clean:
	rm -rf darc-el-backend/dist darc-el-backend/build darc-el-ui/dist darc-el-ui/build
	find . \( -name .git -o -name .venv -o -name node_modules \) -prune -o \
		\( -type d \( -name __pycache__ -o -name .ruff_cache -o -name .pytest_cache \
		-o -name .mypy_cache -o -name htmlcov -o -name '*.egg-info' \) \
		-o -type f \( -name '*.py[co]' -o -name .coverage \) \) -prune -exec rm -rf {} +
# In the dev container each .venv is a mounted volume: it can be emptied, but not removed.
	@for venv in darc-el-backend/.venv darc-el-ui/.venv; do \
		if [ -d "$$venv" ]; then \
			echo "removing $$venv"; \
			find "$$venv" -mindepth 1 -delete || exit 1; \
			rmdir "$$venv" 2>/dev/null || true; \
		fi; \
	done
