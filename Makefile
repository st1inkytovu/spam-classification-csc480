# Full pipeline, in order. `make all-classical` reproduces every classical number on a laptop CPU;
# `make distilbert` needs a GPU (CUDA or Apple MPS, ~3 h on an M5).
PY ?= .venv/bin/python
SR  = $(PY) -m spamrobust

.PHONY: setup verify test perturb llm-pool review run-classical severity-classical distilbert analyze report all-classical

setup:            ## create venv, install pinned deps + package, fetch WordNet
	python3.12 -m venv .venv && $(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .
	$(PY) -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"

verify:           ## data checksums + leakage checks (run first)
	$(SR) verify

test:             ## unit + regression tests
	$(PY) -m pytest -q

perturb:          ## step 5: perturbed test sets -> data/perturbed/
	$(SR) perturb

llm-pool:         ## step 6: clean raw LLM output -> data/llm/llm_pool.csv
	$(SR) llm-pool

review:           ## step 6: manual-review sample -> review/augmentation_review.csv
	$(SR) review-sheet

run-classical:    ## step 7: LR-word, SVM-word, LR-char on every condition, 3 seeds
	$(SR) run --models logreg svm charlr

severity-classical:
	$(SR) severity --models logreg svm charlr

distilbert:       ## step 7: DistilBERT grid + severity (GPU)
	for s in 0 1 2; do $(SR) run --models distilbert --seeds $$s --conditions none dup char eda llm; done
	for s in 0 1 2; do $(SR) run --models distilbert --seeds $$s --sizes 100 --conditions char_sub char_space; done
	$(SR) severity --models distilbert

analyze:          ## step 8: results/*.csv, figures/, report/tables/
	$(SR) analyze

report:           ## compile report/main.pdf
	cd report && latexmk -pdf -interaction=nonstopmode main.tex

all-classical: verify perturb run-classical severity-classical analyze
