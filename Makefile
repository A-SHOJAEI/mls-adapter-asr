PIP ?= .venv/bin/pip
PYTHON ?= .venv/bin/python
VENV_DIR := .venv
VENV_PY := $(VENV_DIR)/bin/python
PIP := $(VENV_DIR)/bin/pip
GET_PIP_SCRIPT := $(VENV_DIR)/get-pip.py
GET_PIP_URL := https://bootstrap.pypa.io/get-pip.py
DEPS_STAMP := $(VENV_DIR)/.deps_installed
CONFIG ?= configs/default.yaml

.PHONY: setup data train eval report all clean

setup: $(DEPS_STAMP)
	@# venv bootstrap: host may lack ensurepip and system pip may be PEP668-managed
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; .venv/bin/python .venv/get-pip.py; fi

$(VENV_PY):
	@if [ ! -d "$(VENV_DIR)" ]; then \
		$(PYTHON) -m venv --without-pip "$(VENV_DIR)"; \
	fi

$(PIP): $(VENV_PY)
	@if [ ! -x "$(PIP)" ]; then \
		if command -v curl >/dev/null 2>&1; then \
			curl -fsSL "$(GET_PIP_URL)" -o "$(GET_PIP_SCRIPT)"; \
		elif command -v wget >/dev/null 2>&1; then \
			wget -qO "$(GET_PIP_SCRIPT)" "$(GET_PIP_URL)"; \
		else \
			$(PYTHON) -c 'import urllib.request; urllib.request.urlretrieve("$(GET_PIP_URL)", "$(GET_PIP_SCRIPT)")'; \
		fi; \
		"$(VENV_PY)" "$(GET_PIP_SCRIPT)" pip==24.3.1 setuptools==75.6.0 wheel==0.45.1; \
		rm -f "$(GET_PIP_SCRIPT)"; \
	fi

$(DEPS_STAMP): requirements.txt pyproject.toml $(PIP)
	@"$(PIP)" install --no-cache-dir -r requirements.txt
	@"$(PIP)" install --no-cache-dir -e .
	@touch "$(DEPS_STAMP)"

data: setup
	@"$(VENV_PY)" -m mls_adapter_asr.cli data --config "$(CONFIG)"

train: setup
	@"$(VENV_PY)" -m mls_adapter_asr.cli train --config "$(CONFIG)"

eval: setup
	@"$(VENV_PY)" -m mls_adapter_asr.cli eval --config "$(CONFIG)"

report: setup
	@"$(VENV_PY)" -m mls_adapter_asr.cli report --config "$(CONFIG)"

all: data train eval report

clean:
	rm -rf artifacts data/manifests data/extracted data/raw data/smoke
