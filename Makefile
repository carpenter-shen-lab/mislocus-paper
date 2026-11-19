# make paper      all 37 tables and figures from the released results, verified (level 1; set MISLOCUS_DATA, MISLOCUS_EXPERT_LABELS, MISLOCUS_PAPER)
# make numbers    the paper's quoted numbers against the built tables
# make test       unit tests
.PHONY: paper numbers test
paper:
	pixi run paper
numbers: paper
	pixi run key-numbers
test:
	pixi run test
