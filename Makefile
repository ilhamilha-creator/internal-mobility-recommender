PY ?= py -3.14
PIP = $(PY) -m pip

API_PORT ?= 8001

.PHONY: setup data split baselines train train-stage2 train-stage3 train-stage4 \
        ablation eval ope test api web report clean lint

setup:
	$(PY) -m pip install -e ".[dev]"

data:
	$(PY) -m src.data.generate --config config/config.yaml
	$(PY) -m src.data.stats --config config/config.yaml
	$(PY) -m src.data.split --config config/config.yaml

baselines:
	$(PY) -m src.eval.baselines --config config/config.yaml

train: train-stage2 train-stage3 train-stage4

train-stage2:
	$(PY) -m src.models.content --config config/config.yaml
	$(PY) -m src.models.als --config config/config.yaml
	$(PY) -m src.models.tower --config config/config.yaml
	$(PY) -m src.models.lightgcn --config config/config.yaml

train-stage3:
	$(PY) -m src.models.sasrec --config config/config.yaml
	$(PY) -m src.models.dcn --config config/config.yaml
	$(PY) -m src.models.calibrate --config config/config.yaml

train-stage4:
	$(PY) -m src.rerank.linucb --config config/config.yaml
	$(PY) -m src.explain.rag --config config/config.yaml

ablation: eval

eval: baselines
	$(PY) -m src.eval.run_eval --config config/config.yaml

ope:
	$(PY) -m src.eval.ope --config config/config.yaml

test:
	$(PY) -m pytest

app:
	@echo "Lancer dans 2 terminaux : make api  puis  make web"

api:
	$(PY) -m uvicorn src.api.main:app --host 0.0.0.0 --port $(API_PORT) --reload

web:
	cd web && npm install && npm run dev

report:
	$(PY) -m src.report.generate --config config/config.yaml

report-full:
	$(PY) -m src.report.senior_report --config config/config.yaml

calibrate:
	$(PY) -m src.models.calibrate --config config/config.yaml

precompute:
	$(PY) -m src.api.precompute --config config/config.yaml

drift:
	$(PY) -m src.eval.drift --config config/config.yaml --window val
	$(PY) -m src.eval.drift --config config/config.yaml --window test

feedback-export:
	$(PY) -m src.api.opsdb export

feedback-ingest:
	$(PY) -m src.data.ingest_feedback --config config/config.yaml

# full learning-loop retrain: ingest feedback then rebuild features+models+eval
retrain: feedback-ingest
	$(MAKE) train eval ope precompute

clean:
	$(PY) -c "import shutil,pathlib; [shutil.rmtree(p,ignore_errors=True) for p in ['data/processed','artifacts','mlruns','experiments']]"
