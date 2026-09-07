#!/bin/bash
set -e
cd /Users/gading/Documents/SDR-main
python3 docx_build/ref_from_template.py docx_build/ieee_a4_template.docx docx_build/ref_ieee_a4.docx >/dev/null
for pair in "researchPaper.tex cameraready" "researchPaper_doubleblind.tex submission"; do
  set -- $pair
  python3 docx_build/prep.py "$1" "docx_build/$2_body.tex" >/dev/null
  pandoc "docx_build/$2_body.tex" --from=latex --to=docx \
    --reference-doc=docx_build/ref_ieee_a4.docx \
    --citeproc --bibliography=references.bib --csl=docx_build/ieee.csl \
    --resource-path=.:sdp_research/results/figures \
    -o "researchPaper_$2.docx"
  python3 docx_build/ieee_layout.py "researchPaper_$2.docx" >/dev/null
  echo "built researchPaper_$2.docx"
done
