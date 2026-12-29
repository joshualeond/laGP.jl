# Prepares Gramacy's Hubble drag simulations for tools/satdrag.blood, or races laGP on what it wrote.
#
#     Rscript tools/satdrag.R prepare            splits data/satdrag/hstHe.dat into training and test runs
#     Rscript tools/satdrag.R race N [NN] [CORES]  times laGP's C code on NN test runs, trained on N, and compares
#
# The data: https://bitbucket.org/gramacylab/tpm/raw/master/data/HST/hstHe.dat (78 MB, 1,000,000 runs).
dir <- "data/satdrag"
args <- commandArgs(TRUE)
M <- 8
save_f64 <- function(x, name) writeBin(as.double(x), file.path(dir, name), endian = "little")
load_f64 <- function(name) { f <- file.path(dir, name); readBin(f, "double", file.size(f) / 8, endian = "little") }

if (args[1] == "prepare") {
  raw <- scan(file.path(dir, "hstHe.dat"), skip = 1, quiet = TRUE)
  dat <- matrix(raw, ncol = 9, byrow = TRUE)
  unit <- apply(dat[, 1:8], 2, function(v) (v - min(v)) / diff(range(v)))
  # The test runs of Gramacy's group's own study: vecchia/satdrag in the laGP repository, seed 1.
  set.seed(1)
  test <- sample(1:nrow(dat), 10000)
  train <- sample((1:nrow(dat))[-test], nrow(dat) - length(test))
  save_f64(t(unit[train, ]), "x.bin")
  save_f64(dat[train, 9], "z.bin")
  save_f64(t(unit[test, ]), "xx.bin")
  save_f64(dat[test, 9], "zz.bin")
}

if (args[1] == "race") {
  # LAGP_LIB=/path/to/library picks another build of laGP, as in tools/bench.R.
  lib <- Sys.getenv("LAGP_LIB", unset = NA)
  if (is.na(lib)) library(laGP) else library(laGP, lib.loc = lib)
  arg <- function(i, default) if (length(args) >= i) as.integer(args[i]) else default
  N <- as.integer(args[2]); NN <- arg(3, 400L); CORES <- arg(4, 8L)
  report <- jsonlite::fromJSON(file.path(dir, "report.json"))
  scaled <- function(name, n) t(matrix(readBin(file.path(dir, name), "double", n * M, endian = "little"), M) / sqrt(report$lengthscales))
  X <- scaled("x.bin", N); XX <- scaled("xx.bin", NN)
  z <- load_f64("z.bin")[1:N]; zz <- load_f64("zz.bin")[1:NN]
  Z <- (z - mean(z)) / sd(z)
  d <- list(start = report$start, min = report$min, max = report$max, mle = TRUE, ab = c(3/2, report$rate))
  shares <- split(seq_len(NN), rep_len(seq_len(CORES), NN))
  for (name in c("nn", "alc", "alc-near")) {
    method <- sub("-near", "", name); close <- if (name == "alc-near") 100 else 1050
    agp <- function(at) aGP(X, Z, XX[at, , drop = FALSE], d = d, g = 1e-4, method = method, close = close, verb = 0)$mean
    s <- system.time(got <- parallel::mclapply(shares, agp, mc.cores = CORES))[["elapsed"]]
    r <- numeric(NN); r[unlist(shares)] <- unlist(got)
    r <- mean(z) + sd(z) * r
    blood <- load_f64(sprintf("mean-%d-%s.bin", N, name))[1:NN]
    trials <- report$trials
    ms <- trials$ms[trials$n == N & trials$method == name] / 1e4
    off <- abs(r - blood) / sd(z)
    rmspe <- function(p) sqrt(mean((100 * (p - zz) / zz)^2))
    cat(sprintf("N = %d %-8s on %d runs, %d cores: R/C %.2f ms a run, Blood %.2f (%.1fx) | rmspe R %.3f%%, Blood %.3f%% | difference / sd: median %.0e, max %.0e, %d over 1e-6\n",
                N, name, NN, CORES, 1000 * s / NN, ms, 1000 * s / NN / ms, rmspe(r), rmspe(blood), median(off), max(off), sum(off > 1e-6)))
  }
}
