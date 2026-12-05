PYTHON ?= python

.PHONY: test run bench docker

test:
	$(PYTHON) -m unittest discover -s tests -v

run:
	$(PYTHON) -m src.main

bench:
	$(PYTHON) -m src.main --steps 10000 --episodes 5

docker:
	docker build -t yubi-market-maker .
	docker run --rm yubi-market-maker
