# Races the Blood port against R's laGP on the same data, after checking that the answers agree.
#
# From the blood/ folder:
#   blood build lagp.tools.bench.main --opt 3 -o bin/lagp-bench
#   Rscript tools/bench.R [N] [NN] [REPS]
#
# LAGP_LIB=/path/to/library picks another build of laGP to race against.
lib <- Sys.getenv("LAGP_LIB", unset = NA)
if (is.na(lib)) library(laGP) else library(laGP, lib.loc = lib)
args <- as.integer(commandArgs(TRUE))
N <- if (length(args) > 0) args[1] else 40000L
NN <- if (length(args) > 1) args[2] else 50L
REPS <- if (length(args) > 2) args[3] else 3L
CORES <- parallel::detectCores()

herbie <- function(X) {
  g <- function(x) exp(-(x - 1)^2) + exp(-0.8 * (x + 1)^2) - 0.05 * sin(8 * (x + 0.1))
  -g(4 * X[, 1] - 2) * g(4 * X[, 2] - 2)
}
borehole <- function(X) {
  rw <- X[, 1] * 0.1 + 0.05; r <- X[, 2] * (50000 - 100) + 100
  Tu <- X[, 3] * (115600 - 63070) + 63070; Hu <- X[, 4] * (1110 - 990) + 990
  Tl <- X[, 5] * (116 - 63.1) + 63.1; Hl <- X[, 6] * (820 - 700) + 700
  L <- X[, 7] * (1680 - 1120) + 1120; Kw <- X[, 8] * (12045 - 9855) + 9855
  m2 <- log(r / rw)
  2 * pi * Tu * (Hu - Hl) / (m2 * (1 + 2 * L * Tu / (m2 * rw^2 * Kw) + Tu / Tl))
}

blood <- function(dir, method, threads) {
  out <- system2("bin/lagp-bench", c(dir, method, REPS), stdout = TRUE, env = paste0("BLOOD_THREADS=", threads))
  ans <- matrix(readBin(file.path(dir, "out.bin"), "double", NN * 5L), nrow = 5)
  list(ms = median(as.numeric(out)), mean = ans[1, ], var = ans[2, ], d = ans[4, ])
}

race <- function(label, f, m) {
  set.seed(42)
  X <- matrix(runif(N * m), ncol = m); Z <- f(X)
  XX <- matrix(runif(NN * m), ncol = m); ZZ <- f(XX)
  d <- darg(NULL, X)
  dir <- file.path("data", label); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  writeBin(as.double(t(X)), file.path(dir, "x.bin"))
  writeBin(as.double(Z), file.path(dir, "z.bin"))
  writeBin(as.double(t(XX)), file.path(dir, "xx.bin"))
  writeLines(sprintf('{"m":%d,"end":50,"close":1050,"start_d":%.17g,"min_d":%.17g,"max_d":%.17g,"shape":%.17g,"rate":%.17g}',
                     m, d$start, d$min, d$max, d$ab[1], d$ab[2]), file.path(dir, "problem.json"))
  fixed <- d; fixed$mle <- FALSE

  for (case in c("alc", "alc-fixed", "nn")) {
    method <- sub("-fixed", "", case); dd <- if (case == "alc-fixed") fixed else d
    agp <- function(at) aGP(X, Z, XX[at, , drop = FALSE], d = dd, g = 1e-4, method = method, close = 1050, verb = 0)
    r_ms <- median(replicate(REPS, 1000 * system.time(r <<- agp(1:NN))[["elapsed"]]))
    # CRAN's macOS build has no OpenMP, so R's parallel time comes from forked workers.
    shares <- split(1:NN, rep(1:CORES, length.out = NN))
    r_par <- median(replicate(REPS, 1000 * system.time(parallel::mclapply(shares, agp, mc.cores = CORES))[["elapsed"]]))

    ports <- if (method == "alc") c(sub("alc", "alc-reference", case), case) else case
    for (port in ports) {
      b1 <- blood(dir, port, 1); bp <- blood(dir, port, CORES)
      cat(sprintf("%-9s %-20s 1 thread: R/C %8.1f ms  Blood %7.1f ms  %6.1fx | %d threads: R/C %7.1f ms  Blood %6.1f ms  %6.1fx | max|mean diff|/sd(Z) %.1e  rmse R %.4g Blood %.4g\n",
                  label, port, r_ms, b1$ms, r_ms / b1$ms, CORES, r_par, bp$ms, r_par / bp$ms,
                  max(abs(b1$mean - r$mean)) / sd(Z), sqrt(mean((r$mean - ZZ)^2)), sqrt(mean((b1$mean - ZZ)^2))))
    }
  }
}

cat(sprintf("laGP %s from %s; N = %d, %d locations, median of %d\n",
            packageVersion("laGP", lib.loc = if (is.na(lib)) NULL else lib), if (is.na(lib)) "the default library" else lib, N, NN, REPS))
race("herbie", herbie, 2L)
race("borehole", borehole, 8L)
