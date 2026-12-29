#!/usr/bin/env Rscript
# Fixed evaluation targets, controlled training changes and new partition seeds.
library(splines)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
out <- file.path(dirname(script), "results")
dir.create(out, showWarnings = FALSE)
save_csv <- function(df, name) {
  numeric <- vapply(df, is.double, logical(1))
  df[numeric] <- round(df[numeric], 12)
  write.csv(df, file.path(out, paste0(name, ".csv")), row.names = FALSE)
}

b <- MASS::Boston[c("dis", "nox", "indus", "tax", "ptratio")]
key <- with(b, paste(indus, tax, ptratio, sep = "|"))
g <- match(key, unique(key))
sizes <- tabulate(g)
groups <- seq_along(sizes)
big <- order(sizes, decreasing = TRUE)[1]
peer <- order(sizes, decreasing = TRUE)[2]
target <- which(g == big)
pool <- which(g != big)
other <- which(g != big & g != peer)
x <- b$dis
y <- b$nox
stopifnot(!anyNA(b), length(groups) == 78L, length(target) == 132L,
          sizes[peer] == 30L, sum(sizes == 30L) == 1L)

# A separate design sample is used ONLY by the crossed knot diagnostic below.
predict_at <- function(train, at, design = train, response = y[train]) {
  z <- (c(x[train], at) - mean(x[train])) / sd(x[train])
  p <- cbind(1, z, z^2, z^3)
  basis <- bs(x[design], df = 5)
  s <- cbind(1, bs(c(x[train], at), knots = attr(basis, "knots"),
                   Boundary.knots = attr(basis, "Boundary.knots"), warn.outside = FALSE))
  idx <- seq_along(train)
  predict_one <- function(m) {
    coef <- lm.fit(m[idx, ], response)$coefficients
    drop(m[-idx, , drop = FALSE] %*% coef)
  }
  pred <- cbind(poly3 = predict_one(p), bs5 = predict_one(s))
  stopifnot(all(is.finite(pred)))
  pred
}

curves <- function(train, test, design = train, response = y[train]) {
  stopifnot(!any(train %in% test), !any(design %in% test))
  predict_at(train, x[test], design, response)
}

compare <- function(train, test, design = train, response = y[train]) {
  pred <- curves(train, test, design, response)
  mse <- colMeans((pred - y[test])^2)
  data.frame(n_train = length(train), n_test = length(test),
             poly3 = unname(mse[1]), bs5 = unname(mse[2]), delta = unname(diff(mse)))
}

# Hold out the largest group, then omit each other group in turn.
# All 77 contrasts use the same test observations.
peers <- groups[groups != big]
omitted <- do.call(rbind, lapply(peers, function(i) {
  data.frame(omitted_size = sizes[i], second_largest = i == peer,
             compare(which(g != big & g != i), target))
}))
save_csv(omitted, "peer_omission")

# With the same 132 targets and 344 training rows, compare dropping the
# second-largest group with dropping the same number of random rows.
set.seed(23001)
random_removal <- replicate(999, compare(sample(pool, length(other)), target)$delta)
save_csv(data.frame(n_train = length(other), n_test = length(target), removed = sizes[peer],
                    n_draws = length(random_removal), observed = compare(other, target)$delta,
                    lo = min(random_removal), median = median(random_removal),
                    hi = max(random_removal), spline_wins = sum(random_removal < 0)),
         "size_control")

# Separate changes in the data used to fit coefficients from changes in knots.
# "Common" uses the intersection of the two training ranges.
common <- target[x[target] >= min(x[other]) & x[target] <= max(x[other])]
samples <- list(with30 = pool, without30 = other)
crossed <- do.call(rbind, lapply(names(samples), function(a) {
  do.call(rbind, lapply(names(samples), function(k) {
    do.call(rbind, lapply(list(target, common), function(test) {
      data.frame(fitted = a, knots = k, scope = if (length(test) == 132) "all" else "common",
                 compare(samples[[a]], test, samples[[k]]))
    }))
  }))
}))
save_csv(crossed, "knot_control")

# Model evaluations on a regular grid, not observed rows.
grid <- seq(1.1, 4.1, by = .025)
grid_pred <- do.call(rbind, lapply(names(samples), function(a) {
  idx <- samples[[a]]
  data.frame(fitted = a, distance = grid, training_min = min(x[idx]), predict_at(idx, grid))
}))
save_csv(grid_pred, "curve_grid")

# Perturb only the pairing of distance with concentration inside the 30-row
# training group. Preserve features, responses as a multiset, and the test set.
set.seed(1)
j <- which(g[pool] == peer)
levels_y <- sort(unique(y[g == peer]))
stopifnot(length(levels_y) == 2L)
lower <- which(g == peer & y == levels_y[1])
upper <- which(g == peer & y == levels_y[2])
deltas <- replicate(999, {
  response <- y[pool]
  response[j] <- sample(response[j])
  compare(pool, target, response = response)$delta
})
save_csv(data.frame(low_nox = levels_y[1], low_n = length(lower), low_mean_dis = mean(x[lower]),
                    high_nox = levels_y[2], high_n = length(upper), high_mean_dis = mean(x[upper]),
                    n_shuffle = length(deltas), observed = compare(pool, target)$delta,
                    lo = min(deltas), p025 = unname(quantile(deltas, .025)),
                    median = median(deltas), p975 = unname(quantile(deltas, .975)),
                    hi = max(deltas), spline_wins = sum(deltas < 0)), "alignment")

# Reverse the roles. Predict the 30 rows with and without the 132 rows in
# training. The two observed response levels are used only for scoring.
reverse_samples <- list(with132 = which(g != peer), without132 = other)
reverse_tests <- list(all = which(g == peer), high = upper, low = lower)
reverse <- do.call(rbind, lapply(names(reverse_samples), function(a) {
  do.call(rbind, lapply(names(reverse_tests), function(k) {
    train <- reverse_samples[[a]]
    test <- reverse_tests[[k]]
    pred <- curves(train, test)
    data.frame(fitted = a, scope = k, nox = mean(y[test]), predicted_poly3 = mean(pred[, 1]),
               predicted_bs5 = mean(pred[, 2]), compare(train, test))
  }))
}))
save_csv(reverse, "reverse_holdout")

# The original 20 runs suggested the co-holdout pattern. Keep them separate
# from the next 200 runs. These runs reuse the same observations.
one_split <- function(seed) {
  set.seed(seed)
  f <- sample(rep(1:10, 8), length(groups))
  fold <- f[g]
  errors <- matrix(NA_real_, length(x), 2)
  for (k in 1:10) {
    test <- which(fold == k)
    errors[test, ] <- (curves(which(fold != k), test) - y[test])^2
  }
  delta <- errors[, 2] - errors[, 1]
  data.frame(seed, together = f[big] == f[peer], full_delta = mean(delta),
             target_delta = mean(delta[target]), rest_delta = mean(delta[pool]),
             peer_delta = mean(delta[g == peer]), other_delta = mean(delta[other]))
}
runs <- do.call(rbind, lapply(1:220, one_split))
save_csv(runs, "co_holdout")

# Change representation of the largest group without changing training size.
# Within each draw, exactly the same 33 rows are tested at all six doses.
# Keep the 30-row group in training. Replace random rows from the other 76 groups.
draw <- function(i) {
  set.seed(25000L + i)
  permutation <- sample(target)
  test <- head(permutation, 33)
  candidates <- tail(permutation, 99)
  background <- sample(other)
  do.call(rbind, lapply(c(0, 5, 15, 33, 66, 99), function(n) {
    train <- c(which(g == peer), head(background, length(other) - n), head(candidates, n))
    stopifnot(length(train) == 374L, sum(g[train] == big) == n)
    data.frame(draw = i, included = n, compare(train, test))
  }))
}
substitutions <- do.call(rbind, lapply(1:200, draw))
summaries <- do.call(rbind, lapply(split(substitutions, substitutions$included), function(z) {
  data.frame(included = z$included[1], runs = nrow(z), n_test = z$n_test[1], n_train = z$n_train[1],
             poly3 = mean(z$poly3), bs5 = mean(z$bs5), delta = mean(z$delta),
             p10_delta = unname(quantile(z$delta, .10)), p90_delta = unname(quantile(z$delta, .90)),
             spline_wins = sum(z$delta < 0))
}))
save_csv(summaries, "representation")
print(summaries)
print(aggregate(cbind(all_win = full_delta < 0, target_win = target_delta < 0) ~
                together + I(seed <= 20), runs, sum))
print(table(runs$seed <= 20, runs$together))

source(file.path(dirname(script), "support.R"))
