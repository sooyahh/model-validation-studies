#!/usr/bin/env Rscript
# Nested leave-one-group-out CV. Only grouped error summaries are written.
library(splines)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
out <- file.path(dirname(script), "results")
dir.create(out, showWarnings = FALSE)

d <- MASS::Boston[c("dis", "nox", "indus", "tax", "ptratio")]
key <- with(d, paste(indus, tax, ptratio, sep = "|"))
id <- match(key, unique(key))
sizes <- tabulate(id)
groups <- seq_along(sizes)
largest <- which.max(sizes)
stopifnot(!anyNA(d), length(groups) == 78L, max(sizes) == 132L)

models <- c(paste0("poly", 1:3), paste0("bs", 3:7), paste0("ns", 3:7))
curves <- function(held) {
  # All transformations, including knots and boundary knots, are fit on train.
  x <- d$dis[!held]
  y <- d$nox[!held]
  test <- d$dis[held]
  fit <- function(basis, new_basis) {
    coefs <- lm.fit(cbind(1, basis), y)$coefficients
    drop(cbind(1, new_basis) %*% coefs)
  }
  pred <- matrix(NA_real_, length(test), length(models), dimnames = list(NULL, models))
  p <- poly(x, 3)
  p_test <- predict(p, test)
  for (j in 1:3) pred[, j] <- fit(p[, seq_len(j)], p_test[, seq_len(j), drop = FALSE])
  for (df in 3:7) {
    b <- bs(x, df = df)
    b_test <- bs(test, knots = attr(b, "knots"), Boundary.knots = attr(b, "Boundary.knots"),
                 warn.outside = FALSE)
    pred[, paste0("bs", df)] <- fit(b, b_test)
    natural <- ns(x, df = df)
    pred[, paste0("ns", df)] <- fit(natural, predict(natural, test))
  }
  # A cubic B-spline with no internal knots spans the cubic polynomial space.
  stopifnot(all(is.finite(pred)), max(abs(pred[, "bs3"] - pred[, "poly3"])) < 1e-8)
  pred
}

# For a pair i,j the training data are identical in both directions.
# When i is outer, only j's error enters its inner score (and vice versa).
inner <- array(NA_real_, c(length(groups), length(groups), length(models)))
for (i in groups) {
  for (j in groups[groups > i]) {
    held <- id == i | id == j
    e2 <- (curves(held) - d$nox[held])^2
    inner[i, j, ] <- colMeans(e2[id[held] == j, , drop = FALSE])
    inner[j, i, ] <- colMeans(e2[id[held] == i, , drop = FALSE])
  }
}

# Predeclared order breaks numerical ties, notably poly3 vs bs3.
choose <- function(score) which(score <= min(score) + 1e-12)[1L]
group_scores <- row_scores <- matrix(NA_real_, length(groups), length(models),
                                    dimnames = list(NULL, models))
for (i in groups) {
  loss <- inner[i, -i, ]
  stopifnot(all(is.na(inner[i, i, ])), all(is.finite(loss)), nrow(loss) == length(groups) - 1L)
  group_scores[i, ] <- colMeans(loss)
  row_scores[i, ] <- colSums(loss * sizes[-i]) / sum(sizes[-i])
}
choices <- cbind(fixed_poly3 = rep(match("poly3", models), length(groups)),
                 group_mse = apply(group_scores, 1, choose),
                 row_mse = apply(row_scores, 1, choose))

# Freeze choices before scoring the held-out groups. Each refit uses all other groups.
outer_mse <- outer_mae <- group_scores
for (i in groups) {
  held <- id == i
  err <- curves(held) - d$nox[held]
  outer_mse[i, ] <- colMeans(err^2)
  outer_mae[i, ] <- colMeans(abs(err))
}
select_loss <- function(x) apply(choices, 2, function(j) x[cbind(groups, j)])
mse <- select_loss(outer_mse)
mae <- select_loss(outer_mae)

score <- function(keep) {
  v <- mse[keep, , drop = FALSE]
  a <- mae[keep, , drop = FALSE]
  n_worst <- ceiling(length(keep) / 10)
  cbind(
    group_mse = colMeans(v),
    row_mse = colSums(v * sizes[keep]) / sum(sizes[keep]),
    worst10_group_mae = apply(a, 2, function(x) mean(sort(x, decreasing = TRUE)[seq_len(n_worst)])),
    p90_group_mae = apply(a, 2, quantile, probs = 0.90, names = FALSE, type = 7)
  )
}
scores <- score(groups)
summary_table <- data.frame(
  rule = colnames(choices), scores,
  largest_choice = models[choices[largest, ]], largest_mse = mse[largest, ],
  largest_mae = mae[largest, ],
  better_groups = colSums(mse < mse[, "fixed_poly3"] - 1e-12),
  tied_groups = colSums(abs(mse - mse[, "fixed_poly3"]) <= 1e-12)
)
selection <- data.frame(
  model = models,
  chosen_by_group = tabulate(choices[, "group_mse"], nbins = length(models)),
  chosen_by_row = tabulate(choices[, "row_mse"], nbins = length(models)),
  inner_group_mse_without_largest = group_scores[largest, ],
  inner_row_mse_without_largest = row_scores[largest, ],
  full_logo_group_mse = colMeans(outer_mse),
  full_logo_row_mse = colSums(outer_mse * sizes) / sum(sizes)
)

# Delete one scored group at a time without changing any training or selection.
# Summarize all 78 paired differences to avoid publishing singleton group errors.
deleted <- lapply(groups, function(i) score(groups[-i]))
deletion <- do.call(rbind, lapply(c("group_mse", "row_mse"), function(rule) {
  delta <- function(s) s[rule, ] - s["fixed_poly3", ]
  changes <- vapply(deleted, delta, numeric(ncol(scores)))
  data.frame(
    rule, metric = colnames(scores), delta_all = delta(scores),
    delta_without_largest = changes[, largest],
    min_delta = apply(changes, 1, min), max_delta = apply(changes, 1, max),
    wins = rowSums(changes < -1e-12), ties = rowSums(abs(changes) <= 1e-12),
    losses = rowSums(changes > 1e-12)
  )
}))

save_table <- function(x, name) {
  cols <- vapply(x, is.double, logical(1))
  x[cols] <- round(x[cols], 12)
  write.csv(x, file.path(out, paste0("nested_", name, ".csv")), row.names = FALSE)
}
save_table(summary_table, "summary")
save_table(selection, "selection")
save_table(deletion, "deletion")
print(summary_table, row.names = FALSE)
print(selection, row.names = FALSE)
print(deletion, row.names = FALSE)
