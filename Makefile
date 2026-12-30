# `make check` is the merge gate: run it before opening a PR. CI runs the
# same target (.github/workflows/check.yml). CPU only; see tests/README.md.
PYTHON ?= python

.PHONY: check check-ace2 lint test config-diff

check: lint test

lint:
	$(PYTHON) -m ruff check .

test:
	$(PYTHON) -m pytest -m "not gpu and not ace2"

# The mini-ACE2 solver smoke test (tests/ace2/): needs fme
# (envs/requirements-ci-ace2.txt) and downloads its checkpoint on first use.
check-ace2:
	$(PYTHON) -m pytest -m ace2

# What BASE -> HEAD changes in the resolved config of CONFIG (every default
# filled in): for a PR that changes a default. HEAD=. is the working tree.
BASE ?= origin/main
HEAD ?= .
config-diff:
	@$(PYTHON) diagnostics/config_diff.py $(CONFIG) $(BASE) $(HEAD)
