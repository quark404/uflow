PYTHON ?= python
TEST_ENV = CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1

.PHONY: test test-fast test-data test-training test-evaluation

test:
	$(TEST_ENV) $(PYTHON) -m unittest discover -s tests -t . -q

test-fast:
	$(TEST_ENV) $(PYTHON) -m tests.helpers.fast_suite

test-data:
	$(TEST_ENV) $(PYTHON) -m unittest discover -s tests/dataloader -t . -q

test-training:
	$(TEST_ENV) $(PYTHON) -m unittest discover -s tests/training -t . -q

test-evaluation:
	$(TEST_ENV) $(PYTHON) -m unittest discover -s tests/evaluation -t . -q
