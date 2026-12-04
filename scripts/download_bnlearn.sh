#!/bin/sh
# Download the twelve network structures used for Table 2 from the bnlearn repository
# (https://www.bnlearn.com/bnrepository/, pages licensed CC BY-SA 3.0 by Marco Scutari; each network credits its
# original publication). The files are not redistributed here. Usage: sh scripts/download_bnlearn.sh <folder>
set -e
OUT=${1:-bnlearn}
mkdir -p "$OUT"
for n in sachs asia child insurance alarm win95pts hepar2 andes; do
  curl -fsSL -o "$OUT/$n.bif.gz" "https://www.bnlearn.com/bnrepository/$n/$n.bif.gz"
done
for n in ecoli70 magic-niab magic-irri arth150; do
  curl -fsSL -o "$OUT/$n.rds" "https://www.bnlearn.com/bnrepository/$n/$n.rds"
done
Rscript scripts/rds2txt.R "$OUT"/ecoli70.rds "$OUT"/magic-niab.rds "$OUT"/magic-irri.rds "$OUT"/arth150.rds
