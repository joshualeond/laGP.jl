# Writes agp.json: what R's laGP answers on a small problem, for ../agp_tests.blood.
# Run from the blood/ folder: Rscript testdata/generate.R
library(laGP)

num <- function(v) paste0("[", paste(sprintf("%.17g", v), collapse = ","), "]")
int <- function(v) paste0("[", paste(sprintf("%d", as.integer(v)), collapse = ","), "]")

set.seed(1)
n <- 400; m <- 2; nn <- 12
herbie <- function(X) {
  g <- function(x) exp(-(x - 1)^2) + exp(-0.8 * (x + 1)^2) - 0.05 * sin(8 * (x + 0.1))
  -g(X[, 1]) * g(X[, 2])
}
X <- matrix(runif(n * m, -2, 2), ncol = m)
Z <- herbie(X)
XX <- matrix(runif(nn * m, -1.9, 1.9), ncol = m)
d <- darg(NULL, X)

run <- function(name, method, d) {
  start <- if (method == "nn") 6 else 6
  out <- aGP(X, Z, XX, start = start, end = 30, d = d, g = 1e-4, method = method, close = 200, verb = 0)
  its <- if (is.null(out$mle)) rep(0, nn) else out$mle$dits
  dhat <- if (is.null(out$mle)) rep(d$start, nn) else out$mle$d
  sprintf('{"name":"%s","mean":%s,"var":%s,"llik":%s,"d":%s,"steps":%s,"ids":%s}',
          name, num(out$mean), num(out$var), num(out$llik), num(dhat), int(its), int(t(out$Xi) - 1))
}
fixed <- d; fixed$mle <- FALSE
cases <- c(run("alc", "alc", d), run("alc-fixed", "alc", fixed), run("nn", "nn", d))

writeLines(sprintf(paste0('{"m":%d,"x":%s,"z":%s,"xx":%s,"end":30,"close":200,',
                          '"start_d":%.17g,"min_d":%.17g,"max_d":%.17g,"shape":%.17g,"rate":%.17g,"cases":[%s]}'),
                   m, num(t(X)), num(Z), num(t(XX)), d$start, d$min, d$max, d$ab[1], d$ab[2],
                   paste(cases, collapse = ",")), "testdata/agp.json")
print(unlist(d))
