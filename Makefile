PY ?= python

.PHONY: setup data run figures test app

setup:
	$(PY) -m pip install -r requirements.txt

run:            ## download Olist (pinned by SHA-256), build DuckDB, write results/ figures/ app/data/
	$(PY) scripts/run_all.py

figures:        ## redraw figures from results/ only
	$(PY) -m lanedelay.figures

test:
	$(PY) -m pytest -q

app:
	streamlit run app/streamlit_app.py
