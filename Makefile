.PHONY: test check
test:
	python3.12 -m unittest discover -s tests
check:
	bash tools/check_data_boundary.sh --tree HEAD
