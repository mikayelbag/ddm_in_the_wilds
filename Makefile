# make setup    virtual environment + cache archives
# make eda      run the EDA notebook (about a minute)
# make figures  paper figures from the committed results (seconds)
# make rq1      re-run RQ1 end to end (about 70 min on 16 cores)
# make rq2      re-run RQ2 end to end (first run computes the C2ST signals)
# make rq3      run the RQ3 notebook (first run computes the signals; writes results/rq3/, every pick in
#               chosen_configs.csv); the paper reads results/rq3_v2/, built from it as the README's recipe says

PYTHON ?= python3
VENV   := .venv
PY     := $(VENV)/bin/python
KERNEL := ddm-in-the-wilds
# nbconvert and the kernel are both taken from the venv, so a jupyter or "python3"
# kernel installed elsewhere on the machine cannot stand in for it
RUN_NB := $(PY) -m nbconvert --to notebook --execute --inplace \
          --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=$(KERNEL)

.PHONY: setup env env-models data eda rq1 rq2 rq3 figures clean-env

setup: env data

env: $(VENV)/.installed

$(VENV)/.installed: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m ipykernel install --sys-prefix --name $(KERNEL) --display-name "Python (ddm-in-the-wilds)"
	touch $@

env-models: env
	$(PY) -m pip install -r requirements-models.txt

data:
	bash scripts/fetch_cache.sh

eda: env
	cd notebooks && ../$(RUN_NB) eda.ipynb

rq1: env
	cd notebooks && ../$(RUN_NB) rq1.ipynb

rq2: env
	cd notebooks && ../$(RUN_NB) rq2.ipynb

rq3: env
	cd notebooks && ../$(RUN_NB) rq3.ipynb

figures: env
	$(PY) scripts/fig_rq1_paper.py
	$(PY) scripts/fig_rq2_paper.py
	$(PY) scripts/fig_rq3_paper.py

clean-env:
	rm -rf $(VENV)
