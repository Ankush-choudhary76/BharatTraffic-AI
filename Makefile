.PHONY: test lint dashboard

test:
	.venv/bin/pytest -v

lint:
	.venv/bin/ruff check src tests dashboard

dashboard:
	.venv/bin/streamlit run dashboard/app.py
