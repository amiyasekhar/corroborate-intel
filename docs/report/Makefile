# Build docs/report/main.pdf.
# Uses latexmk with pdfLaTeX (aaai2027.sty requires pdfTeX). If latexmk is not
# installed, runs the same latexmk in the image built from ./Dockerfile
# (`make image`; texlive/texlive:latest-medium plus newtx and friends).
# `make figures tables` regenerates the figures and tables from results/.

PY ?= python3
TEXLIVE_IMAGE ?= corroborate-report-tex

.PHONY: all pdf figures tables check clean image

all: pdf

pdf: main.pdf

main.pdf: main.tex references.bib aaai2027.sty aaai2027.bst $(wildcard tables/*.tex) $(wildcard figures/*.png)
	@if command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex; \
	elif command -v docker >/dev/null 2>&1; then \
		docker run --rm -v "$(CURDIR)":/work -w /work $(TEXLIVE_IMAGE) latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex; \
	else \
		echo "need latexmk (TeX Live) or docker" >&2; exit 1; \
	fi

figures:
	cd ../.. && $(PY) scripts/make_figures.py

tables:
	cd ../.. && $(PY) scripts/make_tables.py

image:
	docker build -t $(TEXLIVE_IMAGE) .

check:
	cd ../.. && $(PY) scripts/check_claims.py

clean:
	-latexmk -C main.tex 2>/dev/null
	rm -f main.aux main.bbl main.blg main.log main.out main.fls main.fdb_latexmk main.pdf
