# Convert bnlearn Gaussian network objects (.rds) to tab-separated node and edge lists (.edges.tsv).
args <- commandArgs(trailingOnly=TRUE)
for (f in args) {
  x <- readRDS(f)
  out <- sub("\\.rds$", ".edges.tsv", f)
  con <- file(out, "w")
  for (nm in names(x)) {
    nd <- unclass(x[[nm]])
    sdv <- if (!is.null(nd$sd)) nd$sd else NA
    writeLines(paste("NODE", nm, sdv, sep="\t"), con)
    co <- nd$coefficients
    for (p in nd$parents) writeLines(paste("EDGE", p, nm, co[[p]], sep="\t"), con)
  }
  close(con)
  cat(f, length(names(x)), "\n")
}
