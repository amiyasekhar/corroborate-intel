# Local pdfLaTeX build environment for main.tex (CI uses xu-cheng/latex-action instead).
# texlive/texlive:latest-medium plus the packages aaai2027.sty needs that the medium scheme lacks.
FROM texlive/texlive:latest-medium
RUN tlmgr install newtx fontaxes xstring kastrup boondox txfonts newfloat placeins caption algorithms listings
