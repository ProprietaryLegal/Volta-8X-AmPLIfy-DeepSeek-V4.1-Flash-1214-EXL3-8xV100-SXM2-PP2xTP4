.PHONY: test check
test:
	python3 -m unittest discover -s tests
check:
	bash tools/check_data_boundary.sh --tree HEAD
