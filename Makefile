COMPOSE = docker compose -f docker-compose.yml
HOSTS   = csl.local api.csl.local

# Ports come from .env if present, so make and compose always agree on them.
# Nothing here has to be stopped to run this stack: pick a free port instead.
-include .env

CSL_PORT          ?= 3200
CSL_NOTEBOOK_PORT ?= 8889

URL      = http://csl.local:$(CSL_PORT)
API_URL  = http://api.csl.local:$(CSL_PORT)
# Use 127.0.0.1, not localhost: macOS resolves localhost to ::1 first, and both
# OrbStack and Docker Desktop reset IPv6-forwarded connections.
FALLBACK = http://127.0.0.1:$(CSL_PORT)

.DEFAULT_GOAL := help

# -------------------------------
# Stack
# -------------------------------

.PHONY: up
up: check-ports ## Build if needed and start the whole stack
	$(COMPOSE) up -d --build
	@echo ""
	@echo "  dashboard   $(URL)"
	@echo "  api docs    $(API_URL)/docs"
	@echo "  no hosts entry yet?  $(FALLBACK)  (works without one)"
	@echo ""
	@echo "  First load fits the models, which takes a few seconds, then it is cached."
	@echo "  Run 'make hosts' once if csl.local does not resolve."

.PHONY: check-ports
check-ports: ## Report a port clash before docker does, with the fix
	@if lsof -nP -iTCP:$(CSL_PORT) -sTCP:LISTEN >/dev/null 2>&1 \
	   && ! $(COMPOSE) ps --format '{{.Ports}}' 2>/dev/null | grep -q ':$(CSL_PORT)->'; then \
		echo ""; \
		echo "  Port $(CSL_PORT) is already taken by something else:"; \
		lsof -nP -iTCP:$(CSL_PORT) -sTCP:LISTEN 2>/dev/null \
			| awk 'NR>1 {print "    " $$1 " (pid " $$2 ")"}' | sort -u; \
		echo ""; \
		echo "  Nothing needs stopping. Use a different port instead:"; \
		echo ""; \
		echo "      CSL_PORT=3300 make up"; \
		echo ""; \
		echo "  or write it once into .env so it sticks:"; \
		echo ""; \
		echo "      echo CSL_PORT=3300 >> .env"; \
		echo ""; \
		exit 1; \
	fi
	@echo "  port $(CSL_PORT) is available"

.PHONY: down
down: ## Stop the stack, keep the cached market data
	$(COMPOSE) down

.PHONY: build
build: ## Build all images
	$(COMPOSE) build

.PHONY: rebuild
rebuild: ## Build from scratch, ignoring the layer cache
	$(COMPOSE) build --no-cache

.PHONY: restart
restart: ## Restart every service
	$(COMPOSE) restart

.PHONY: ps
ps: ## Show container status
	$(COMPOSE) ps

.PHONY: logs
logs: ## Tail logs for the whole stack
	$(COMPOSE) logs -f

.PHONY: clean
clean: ## Stop the stack AND delete the cached market data volume
	$(COMPOSE) down -v --remove-orphans

# -------------------------------
# Individual services
# -------------------------------

.PHONY: api
api: ## Start just the API
	$(COMPOSE) up -d csl_api

.PHONY: api-logs
api-logs: ## Tail API logs
	$(COMPOSE) logs -f csl_api

.PHONY: api-bash
api-bash: ## Shell into the API container
	$(COMPOSE) exec csl_api bash

.PHONY: api-restart
api-restart:
	$(COMPOSE) restart csl_api

.PHONY: web
web: ## Start just the dashboard
	$(COMPOSE) up -d csl_web

.PHONY: web-logs
web-logs: ## Tail dashboard logs
	$(COMPOSE) logs -f csl_web

.PHONY: web-bash
web-bash: ## Shell into the dashboard container
	$(COMPOSE) exec csl_web sh

.PHONY: nginx-logs
nginx-logs: ## Tail proxy logs
	$(COMPOSE) logs -f nginx

.PHONY: nginx-reload
nginx-reload: ## Apply a change to nginx/default.conf without a restart
	$(COMPOSE) exec nginx nginx -s reload

# -------------------------------
# Tests and checks
# -------------------------------

.PHONY: test
test: test-core test-api test-web ## Run every check, in containers

.PHONY: test-core
test-core: ## core: 100 tests, offline
	$(COMPOSE) run --rm --no-deps -w /app/core csl_api pytest -q

.PHONY: test-api
test-api: ## api: 59 tests, offline
	$(COMPOSE) run --rm --no-deps -w /app/api csl_api pytest -q

.PHONY: test-web
test-web: ## web: typecheck + lint (needs the builder stage's devDependencies)
	$(COMPOSE) --profile ci run --rm web_ci

.PHONY: lint
lint: ## Ruff over core, notebooks and api
	$(COMPOSE) run --rm --no-deps -w /app/core csl_api ruff check . ../notebooks
	$(COMPOSE) run --rm --no-deps -w /app/api csl_api ruff check .

.PHONY: export
export: ## Precompute the dashboard's static JSON into web/public/data
	cd core && python3 -m venv .venv 2>/dev/null || true
	cd core && .venv/bin/pip install -q -e ".[data]" 2>/dev/null || true
	cd core && .venv/bin/python scripts/export_static.py --out ../web/public/data
	@echo ""
	@echo "  wrote web/public/data. Serve it with:"
	@echo "      cd web && NEXT_PUBLIC_API_BASE= npm run dev"
	@echo "  Leaving NEXT_PUBLIC_API_BASE empty is what selects static mode."

.PHONY: export-quick
export-quick: ## Same, but one product and one scenario, for a smoke test
	cd core && .venv/bin/python scripts/export_static.py --quick --out ../web/public/data

.PHONY: demo
demo: ## Print the strategy comparison table from inside the container
	$(COMPOSE) run --rm --no-deps -w /app/core csl_api python scripts/demo.py

# -------------------------------
# Notebook
# -------------------------------

.PHONY: notebook
notebook: ## Start JupyterLab with csl installed (no token)
	$(COMPOSE) --profile notebook up -d csl_notebook
	@echo ""
	@echo "  JupyterLab   http://127.0.0.1:$(CSL_NOTEBOOK_PORT)/lab/tree/01-leakage-audit.ipynb"
	@echo "  Installing the plotting stack on first run takes a moment;"
	@echo "  'make notebook-logs' to watch."

.PHONY: notebook-logs
notebook-logs:
	$(COMPOSE) logs -f csl_notebook

.PHONY: notebook-down
notebook-down:
	$(COMPOSE) --profile notebook stop csl_notebook

# -------------------------------
# Local hostnames
# -------------------------------

.PHONY: hosts
hosts: ## Add csl.local and api.csl.local to /etc/hosts (asks for sudo)
	@for h in $(HOSTS); do \
		if grep -qE "^[^#]*[[:space:]]$$h([[:space:]]|$$)" /etc/hosts; then \
			echo "  already present: $$h"; \
		else \
			echo "127.0.0.1	$$h" | sudo tee -a /etc/hosts > /dev/null && echo "  added: $$h"; \
		fi; \
	done

.PHONY: hosts-check
hosts-check: ## Report whether the local hostnames resolve
	@for h in $(HOSTS); do \
		if grep -qE "^[^#]*[[:space:]]$$h([[:space:]]|$$)" /etc/hosts; then \
			echo "  ok      $$h"; \
		else \
			echo "  MISSING $$h   (run 'make hosts')"; \
		fi; \
	done

# -------------------------------
# Native development
# -------------------------------
# Containers are for onboarding, parity and shipping. For tight iteration the
# native loop is faster — pytest and Next's HMR both beat a rebuild.

.PHONY: dev
dev: ## Print the native two-terminal workflow
	@echo "  terminal 1:  cd api && .venv/bin/csl-api"
	@echo "  terminal 2:  cd web && npm run dev"
	@echo ""
	@echo "  Then http://localhost:3000 — web/.env.local points at :8000."
	@echo "  First-time setup: make setup-native"

.PHONY: setup-native
setup-native: ## Create the native venvs and install everything
	cd core && python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev,data,notebooks]"
	cd api && python3 -m venv .venv \
		&& .venv/bin/pip install -q -e "../core[data]" \
		&& .venv/bin/pip install -q -e ".[dev]"
	cd web && npm install
	@echo "  done — 'make dev' for the workflow"

# -------------------------------
# Help
# -------------------------------

.PHONY: help
help: ## Show this help
	@echo "crypto-signal-lab"
	@echo ""
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1m%-16s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Start here:  make hosts && make up"
	@echo "  Ports:       dashboard $(CSL_PORT), notebook $(CSL_NOTEBOOK_PORT)"
	@echo "               override with CSL_PORT=3300 make up, or put it in .env"
