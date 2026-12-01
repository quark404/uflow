PYTHON ?= python
TEST_TMPDIR ?= $(HOME)/uflow-scratch/t
TORCHINDUCTOR_CACHE_DIR ?= $(HOME)/uflow-scratch/cache/inductor
TRITON_CACHE_DIR ?= $(HOME)/uflow-scratch/cache/triton
TEST_ENV = CUDA_VISIBLE_DEVICES='' TMPDIR="$(TEST_TMPDIR)" TMP="$(TEST_TMPDIR)" TEMP="$(TEST_TMPDIR)" TORCHINDUCTOR_CACHE_DIR="$(TORCHINDUCTOR_CACHE_DIR)" TRITON_CACHE_DIR="$(TRITON_CACHE_DIR)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1

.PHONY: test test-fast test-data test-training test-evaluation test-dirs

test-dirs:
	mkdir -p "$(TEST_TMPDIR)" "$(TORCHINDUCTOR_CACHE_DIR)" "$(TRITON_CACHE_DIR)"

test: test-dirs
	$(TEST_ENV) $(PYTHON) -m unittest discover -s tests -t . -q

test-fast: test-dirs
	$(TEST_ENV) $(PYTHON) -m tests.helpers.fast_suite

test-data: test-dirs
	$(TEST_ENV) $(PYTHON) -m unittest discover -s tests/dataloader -t . -q

test-training: test-dirs
	$(TEST_ENV) $(PYTHON) -m unittest discover -s tests/training -t . -q

test-evaluation: test-dirs
	$(TEST_ENV) $(PYTHON) -m unittest discover -s tests/evaluation -t . -q
