.PHONY: format test

format:
	python -m ruff format .
	python -m ruff check --fix .

test:
	python -m pytest -ra
