# Compare real grouping with random memberships that keep every group's size.
# Called by analysis.R after diagnostics.R. Use the same permutation for all
# 20 seeds within a replicate, so each pseudo-group stays intact across runs.

real_folds <- vapply(1:20, function(s) make_folds(units$covariates, s), integer(nrow(d)))
target_sizes <- apply(real_folds, 2, tabulate, nbins = 10)

paired_loss <- function(fold) {
  # This change of polynomial basis spans the same cubic space as poly().
  # Shift and scale using training distances for numerical conditioning.
  losses <- matrix(NA_real_, nrow(d), 2L)
  for (k in 1:10) {
    held <- fold == k
    x <- d$dis[!held]
    y <- d$nox[!held]
    z <- (d$dis - mean(x)) / sd(x)
    design <- cbind(1, z, z^2, z^3)
    cubic <- design[held, ] %*% lm.fit(design[!held, ], y)$coefficients
    train <- bs(x, df = 5)
    test <- bs(d$dis[held], knots = attr(train, "knots"),
               Boundary.knots = attr(train, "Boundary.knots"), warn.outside = FALSE)
    spline <- cbind(1, test) %*% lm.fit(cbind(1, train), y)$coefficients
    losses[held, ] <- (cbind(cubic, spline) - d$nox[held])^2
  }
  stopifnot(all(is.finite(losses)))
  colMeans(losses)
}

run_assignment <- function(replicate) {
  index <- seq_len(nrow(d))
  if (replicate > 0L) {
    set.seed(7300L + replicate)
    index <- sample(index)
  }
  folds <- real_folds[index, ]
  stopifnot(identical(apply(folds, 2, tabulate, nbins = 10), target_sizes))
  scores <- apply(folds, 2, paired_loss)
  if (replicate == 0L) {
    original <- by_seed[by_seed$split == "covariates", ]
    stopifnot(max(abs(scores[1, ] - original$mse_poly3)) < 1e-9,
              max(abs(scores[2, ] - original$mse_bs5)) < 1e-9)
  }
  delta <- scores[2, ] - scores[1, ]
  data.frame(assignment = if (replicate == 0L) "observed" else "shuffled",
             replicate, mean_poly3 = mean(scores[1, ]), mean_bs5 = mean(scores[2, ]),
             mean_delta = mean(delta), bs5_wins = sum(delta < 0))
}

control <- do.call(rbind, lapply(0:99, run_assignment))
save_table(control, "group_control.csv")
print(control[1, ])
print(summary(control[-1, c("mean_delta", "bs5_wins")]))
