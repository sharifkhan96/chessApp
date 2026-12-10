# Build the paper.
#
#   make            -> main.pdf with pdflatex + bibtex (needs a TeX distribution;
#                      this is also what arXiv runs on the uploaded source)
#   make nolatex    -> activechess-paper.pdf without TeX, via pandoc + LibreOffice
#   make clean
#
# arXiv upload: main.tex, refs.bib, main.bbl (produced by `make`) and figures/.

TEX = main
BUILD = build
PY ?= python3

all: $(TEX).pdf

$(TEX).pdf: $(TEX).tex refs.bib figures/*.png
	pdflatex -interaction=nonstopmode $(TEX)
	bibtex $(TEX)
	pdflatex -interaction=nonstopmode $(TEX)
	pdflatex -interaction=nonstopmode $(TEX)

reference.docx: tools/make_reference_docx.py
	$(PY) tools/make_reference_docx.py reference.docx

nolatex: $(TEX).tex refs.bib reference.docx
	mkdir -p $(BUILD)
	$(PY) tools/prep_for_pandoc.py $(TEX).tex $(BUILD)/activechess-paper.tex
	pandoc $(BUILD)/activechess-paper.tex --resource-path=. --citeproc --bibliography=refs.bib \
	    --reference-doc=reference.docx --number-sections -M link-citations=true \
	    -M reference-section-title=References \
	    -o $(BUILD)/activechess-paper.docx
	$(PY) tools/fix_docx_page.py $(BUILD)/activechess-paper.docx
	soffice --headless --convert-to pdf --outdir . $(BUILD)/activechess-paper.docx

clean:
	rm -rf $(BUILD) $(TEX).aux $(TEX).bbl $(TEX).blg $(TEX).log $(TEX).out

.PHONY: all nolatex clean
