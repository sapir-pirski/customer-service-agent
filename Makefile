.PHONY: help setup cli streamlit mcp test eval ci clean

PYTHON ?= .venv/bin/python
STREAMLIT ?= .venv/bin/streamlit
SESSION ?= default
USER ?=

help:
	@printf '%s\n' 'Available commands:'
	@printf '  %-12s %s\n' 'make setup' 'Create venv, install dependencies, and start CLI'
	@printf '  %-12s %s\n' 'make cli' 'Run the CLI with SESSION=<id> and optional USER=<id>'
	@printf '  %-12s %s\n' 'make streamlit' 'Run the Streamlit chat UI'
	@printf '  %-12s %s\n' 'make mcp' 'Run the FastMCP stdio server'
	@printf '  %-12s %s\n' 'make test' 'Run unit tests'
	@printf '  %-12s %s\n' 'make eval' 'Run deterministic evaluation gate'
	@printf '  %-12s %s\n' 'make ci' 'Run local CI-equivalent checks'
	@printf '  %-12s %s\n' 'make clean' 'Remove local generated Python caches'

setup:
	bash run_full_project.sh --session $(SESSION) $(if $(USER),--user $(USER),)

cli:
	$(PYTHON) main.py --session $(SESSION) $(if $(USER),--user $(USER),)

streamlit:
	$(STREAMLIT) run streamlit_app.py

mcp:
	$(PYTHON) mcp_server.py

test:
	$(PYTHON) -m unittest discover -v

eval:
	$(PYTHON) scripts/evaluate_agent.py --runs 1

ci:
	$(PYTHON) -m compileall src scripts tests
	bash -n run_full_project.sh
	$(PYTHON) -m unittest discover -v
	$(PYTHON) scripts/evaluate_agent.py --runs 1

clean:
	find . -path './.venv' -prune -o -name '__pycache__' -type d -prune -exec rm -rf {} +
