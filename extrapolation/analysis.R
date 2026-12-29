#!/usr/bin/env Rscript
# Repeated cross-validation of fixed curves. No individual records are saved.
library(splines)

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
out <- file.path(dirname(script), "results")
dir.create(out, showWarnings = FALSE)

d <- MASS::Boston[c("dis", "nox", "indus", "tax", "ptratio")]
stopifnot(nrow(d) == 506L, !anyNA(d), sum(d$dis == max(d$dis)) == 1L)

# Keep the original order of first appearance when assigning groups to folds.
group_id <- function(key) match(key, unique(key))
key <- with(d, paste(indus, tax, ptratio, sep = "|"))
units <- list(
  row = seq_len(nrow(d)),
  covariates = group_id(key),
  # For comparison with the original analysis only. This split uses the outcome.
  legacy_with_nox = group_id(paste(key, d$nox, sep = "|"))
)
stopifnot(max(units$covariates) == 78L, max(units$legacy_with_nox) == 98L)

make_folds <- function(id, seed, k = 10L) {
  set.seed(seed)
  n <- max(id)
  # Match the fold sampler used by boot::cv.glm in the source analysis.
  folds <- sample(rep(seq_len(k), ceiling(n / k)), n)[id]
  stopifnot(length(unique(folds)) == k, nrow(unique(cbind(id, folds))) == n)
  folds
}

fit_pair <- function(train, test) {
  # Estimate knots from training rows only. Evaluate the same basis outside
  # the training range deliberately, recording the extreme point's error below.
  basis <- bs(train$dis, df = 5)
  new_basis <- bs(test$dis, knots = attr(basis, "knots"),
                  Boundary.knots = attr(basis, "Boundary.knots"), warn.outside = FALSE)
  coefs <- lm.fit(cbind(1, basis), train$nox)$coefficients
  cbind(
    poly3 = predict(lm(nox ~ poly(dis, 3), data = train), test),
    bs5 = drop(cbind(1, new_basis) %*% coefs)
  )
}

evaluate <- function(split, seed) {
  id <- units[[split]]
  folds <- make_folds(id, seed)
  errors <- matrix(NA_real_, nrow(d), 3L)
  for (k in unique(folds)) {
    held <- folds == k
    train <- d[!held, ]
    test <- d[held, ]
    pred <- cbind(fit_pair(train, test),
                  poly9 = predict(lm(nox ~ poly(dis, 9), data = train), test))
    errors[held, ] <- (pred - d$nox[held])^2
  }
  stopifnot(all(is.finite(errors)))
  # Every row has equal weight, even when group sizes differ.
  mse <- colMeans(errors)
  share <- errors[which.max(d$dis), ] / colSums(errors)
  data.frame(
    split, n_units = max(id), seed,
    mse_poly3 = mse[1], mse_bs5 = mse[2], mse_poly9 = mse[3],
    delta_bs5_minus_poly3 = mse[2] - mse[1],
    max_dis_share_poly3 = share[1], max_dis_share_bs5 = share[2],
    max_dis_share_poly9 = share[3]
  )
}

by_seed <- do.call(rbind, lapply(names(units), function(split) {
  do.call(rbind, lapply(1:20, function(seed) evaluate(split, seed)))
}))
summary_table <- do.call(rbind, lapply(names(units), function(name) {
  x <- by_seed[by_seed$split == name, ]
  with(x, data.frame(
    split = name, n_units = n_units[1], largest_unit = max(table(units[[name]])),
    runs = nrow(x),
    mean_mse_poly3 = mean(mse_poly3), mean_mse_bs5 = mean(mse_bs5),
    mean_mse_poly9 = mean(mse_poly9), mean_delta = mean(delta_bs5_minus_poly3),
    bs5_wins = sum(mse_bs5 < mse_poly3),
    median_max_dis_share_poly3 = median(max_dis_share_poly3),
    median_max_dis_share_bs5 = median(max_dis_share_bs5),
    median_max_dis_share_poly9 = median(max_dis_share_poly9)
  ))
}))

# Check the reproduced runs against the original seed-level output.
baseline <- summary_table[summary_table$split %in% c("row", "legacy_with_nox"), ]
stopifnot(
  all(abs(baseline$mean_mse_poly3 - c(0.003880400, 0.004420257)) < 1e-8),
  all(abs(baseline$mean_mse_bs5 - c(0.003708412, 0.004414432)) < 1e-8),
  all(baseline$bs5_wins == c(20L, 12L)),
  all(summary_table$median_max_dis_share_poly9 <= 1)
)

save_table <- function(x, filename) {
  numeric_cols <- vapply(x, is.double, logical(1))
  x[numeric_cols] <- round(x[numeric_cols], 10)
  write.csv(x, file.path(out, filename), row.names = FALSE)
}
save_table(by_seed, "by_seed.csv")
save_table(summary_table, "summary.csv")
print(summary_table, row.names = FALSE)

source(file.path(dirname(script), "diagnostics.R"))
source(file.path(dirname(script), "placebo.R"))
