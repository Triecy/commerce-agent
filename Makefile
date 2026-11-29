# Commerce Agent developer commands. Run `make help` for the list.
SHELL := /bin/bash
.DEFAULT_GOAL := help

UV      ?= uv
COMPOSE := docker compose -f deploy/compose.yml --env-file .env --profile core

.PHONY: help install up down ps logs stack-check test lint typecheck fmt audit profile-categories test-integration coverage migrate data data-reset chunks eval-e1 eval-e3 fr-k5-estimate fr-k5-draft fr-k5-validate-check eval-k5-retrieval llm-spend check require-docker

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

install: ## Create .venv from uv.lock (exact pinned versions)
	$(UV) sync --locked

.env:
	@echo "No .env found; creating it from .env.example (local dev defaults)."
	cp .env.example .env

require-docker:
	@command -v docker >/dev/null 2>&1 || { echo "Docker is not installed. See README.md (Prerequisites)."; exit 1; }

up: require-docker .env ## Start Postgres (pgvector) + Redis and wait until both are healthy
	$(COMPOSE) up -d --wait --wait-timeout 120
	@bash deploy/scripts/stack-check.sh "$(COMPOSE)"

down: require-docker .env ## Stop the stack (named volumes are kept)
	$(COMPOSE) down

ps: require-docker .env ## Show service status
	$(COMPOSE) ps

logs: require-docker .env ## Tail service logs
	$(COMPOSE) logs -f --tail=100

stack-check: require-docker .env ## Verify pgvector is installed and Redis answers
	@bash deploy/scripts/stack-check.sh "$(COMPOSE)"

test: ## Run unit tests (offline, no API keys)
	$(UV) run pytest tests/unit

COVERAGE_MODULES := commerce_agent.common.resilience commerce_agent.common.llm
coverage: ## Unit-test line coverage of core modules (NFR-6: at least 80%)
	$(UV) run pytest tests/unit -q $(addprefix --cov=,$(COVERAGE_MODULES)) \
		--cov-report=term-missing --cov-fail-under=80

# testcontainers needs the Docker socket of the active context (Colima on the owner's Mac).
DOCKER_HOST ?= $(shell docker context inspect --format '{{.Endpoints.docker.Host}}' 2>/dev/null)

test-integration: require-docker ## Integration tests against real containers (testcontainers)
	DOCKER_HOST=$(DOCKER_HOST) TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE=/var/run/docker.sock \
		$(UV) run pytest tests/integration -m integration

lint: ## Ruff lint + format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

typecheck: ## mypy (strict for commerce_agent.common)
	$(UV) run mypy

fmt: ## Auto-format and apply safe lint fixes
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

migrate: .env ## Apply database migrations (alembic upgrade head); needs `make up`
	$(UV) run alembic upgrade head

data: migrate ## P1: download (pinned), split, simulate inventory, load Postgres; idempotent
	$(UV) run python -m commerce_agent.data.pipeline

data-reset: .env ## Drop all P1 tables and rebuild them from scratch (destroys loaded data)
	$(UV) run alembic downgrade base
	$(MAKE) data

chunks: migrate ## P3/FR-K1: select reviews, chunk, embed (bge-small, CPU) and load item_chunks; idempotent
	@test -f data/processed/video_games/test.csv.gz || { echo "No P1 outputs; run 'make up && make data' first."; exit 1; }
	$(UV) run --locked --group ml python -m commerce_agent.rag.build

eval-e1: ## P2/E1: tune on validation, test once, write docs/results/e1/<commit>/ (no LLM)
	@test -f data/processed/video_games/test.csv.gz || { echo "No P1 outputs; run 'make up && make data' first."; exit 1; }
	$(UV) run --locked --group ml python -m commerce_agent.rec.eval.e1

eval-e3: ## P3/E3: retrieval ablation (FTS / dense / hybrid / +cross-encoder, chunking, top-k); no LLM
	@test -f docs/results/p3-chunk-stats.json || { echo "No chunks; run 'make chunks' first."; exit 1; }
	$(UV) run --locked --group ml python -m commerce_agent.rag.eval.e3

fr-k5-estimate: ## P3b/FR-K5: budget-guard estimate for drafting the evaluation questions (no API call)
	LLM_PROVIDER=claude $(UV) run python -m commerce_agent.rag.eval.questions estimate

fr-k5-draft: ## P3b/FR-K5: draft questions with Claude (Batch API, paid, budget-guarded) and write the human-check file
	LLM_PROVIDER=claude $(UV) run python -m commerce_agent.rag.eval.questions draft

fr-k5-validate-check: ## P3b/FR-K5: validate the owner's human-check CSV (no retrieval, no LLM)
	$(UV) run python -m commerce_agent.rag.eval.k5_retrieval --validate-only

eval-k5-retrieval: ## P3b/FR-K5: BM25 + CE@20 vs BM25 + dense + CE@20 on the human-checked questions (no LLM)
	$(UV) run --locked --group ml python -m commerce_agent.rag.eval.k5_retrieval

llm-spend: ## Actual LLM spend per experiment vs the ADR-0006 caps (reads docs/results/llm-spend.jsonl)
	$(UV) run python -m commerce_agent.common.llm.spend

profile-categories: ## P1: profile candidate Amazon categories (downloads ~570 MB to data/raw)
	$(UV) run python -m commerce_agent.data.profile --with-meta --out docs/results/p1-category-profiling.json

PIP_AUDIT_VERSION ?= 2.10.1
# Accepted findings (each needs a reason; review when the pin changes):
# - PYSEC-2025-194 / CVE-2025-3000: torch.jit.script memory corruption on local input.
#   The project never calls torch.jit; torch is capped < 2.12 because 2.12+ has no
#   macOS 13 wheel (ADR-0012). torch is only in the optional `ml` group (offline eval).
# - PYSEC-2026-3447 (MANIFEST.in glob matching when building sdists) and
#   GHSA-xmj3-9gf7-h52w (Windows path escape in legacy wheel installs): setuptools is
#   only pulled in by torch 2.11, which pins setuptools<82. We build no sdists with it and
#   do not run on Windows. Both go away when the torch cap is lifted.
AUDIT_IGNORE := --ignore-vuln PYSEC-2025-194 --ignore-vuln PYSEC-2026-3447 \
	--ignore-vuln GHSA-xmj3-9gf7-h52w
AUDIT_REQ := .audit-requirements.txt

audit: ## Scan locked dependencies for known vulnerabilities (pip-audit, NFR-5)
	$(UV) export --frozen --all-groups --format requirements-txt --no-emit-project --quiet -o $(AUDIT_REQ)
	$(UV)x --from pip-audit==$(PIP_AUDIT_VERSION) pip-audit -r $(AUDIT_REQ) \
		--disable-pip --require-hashes --progress-spinner off $(AUDIT_IGNORE); \
		status=$$?; rm -f $(AUDIT_REQ); exit $$status

check: lint typecheck test ## Everything CI runs (blocking); `make audit` runs separately
