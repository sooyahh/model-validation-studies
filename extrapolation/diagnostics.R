# Called by analysis.R. Hold the folds fixed while changing who is scored or trained on.
id <- units$covariates
largest <- id == which.max(tabulate(id))
stopifnot(sum(largest) == 132L)

diagnose <- function(seed, refit = FALSE, fold = make_folds(id, seed)) {
  keep <- !refit | !largest
  do.call(rbind, lapply(seq_len(max(fold)), function(k) {
    held <- keep & fold == k
    train <- d[keep & fold != k, ]
    test <- d[held, ]
    stopifnot(nrow(test) > 0)
    limits <- range(train$dis)
    has_largest <- any(largest[fold == k])
    pred <- cbind(fit_pair(train, test),
                  ns5 = predict(lm(nox ~ ns(dis, df = 5), data = train), test))
    stopifnot(all(is.finite(pred)))
    data.frame(
      seed, fold = k, refit, train_min = limits[1], train_max = limits[2],
      below = test$dis < limits[1], above = test$dis > limits[2],
      role = ifelse(largest[held], "largest", if (has_largest) "same_fold" else "other_folds"),
      pred - test$nox, row.names = NULL
    )
  }))
}

collect_runs <- function(refit) {
  x <- do.call(rbind, lapply(1:20, diagnose, refit = refit))
  x$inside <- !(x$below | x$above)
  x
}
full <- collect_runs(FALSE)
reduced <- collect_runs(TRUE)

# Fold-level ranges refer only to training data. The residuals live in memory.
folds <- aggregate(
  cbind(n = rep(1L, length(seed)), n_largest = as.integer(role == "largest"),
        n_below = as.integer(below), n_above = as.integer(above),
        sse_poly3 = poly3^2, sse_bs5 = bs5^2, sse_ns5 = ns5^2) ~
    refit + seed + fold + train_min + train_max,
  data = rbind(full, reduced), FUN = sum
)
folds <- folds[order(folds$refit, folds$seed, folds$fold), ]

# Partition the original 20 runs into disjoint cells. Delta is always relative
# to the cubic polynomial. Use sums so each cell's contribution is additive.
decomposition <- aggregate(
  cbind(n = rep(1L, length(seed)), n_below = as.integer(below), n_above = as.integer(above),
        sse_poly3 = poly3^2, sse_bs5 = bs5^2, sse_ns5 = ns5^2,
        delta_sse_bs5 = bs5^2 - poly3^2, delta_sse_ns5 = ns5^2 - poly3^2,
        bias_poly3 = poly3, bias_bs5 = bs5, bias_ns5 = ns5) ~ role + inside,
  data = full, FUN = sum
)
bias <- grep("^bias_", names(decomposition))
decomposition[bias] <- decomposition[bias] / decomposition$n

score <- function(x, scenario) {
  data.frame(scenario, aggregate(
    cbind(n = rep(1L, length(seed)), mse_poly3 = poly3^2,
          mse_bs5 = bs5^2, mse_ns5 = ns5^2) ~ seed,
    data = x, FUN = sum
  ))
}
scenarios <- rbind(
  score(full, "all"),
  score(full[full$inside, ], "inside"),
  score(full[full$role != "largest", ], "score_without_largest"),
  score(reduced, "refit_without_largest"),
  score(reduced[reduced$inside, ], "refit_inside")
)
mse <- grep("^mse_", names(scenarios))
scenarios[mse] <- scenarios[mse] / scenarios$n

original <- by_seed[by_seed$split == "covariates", ]
replay <- scenarios[scenarios$scenario == "all", ]
stopifnot(
  all(replay$seed == original$seed),
  max(abs(replay$mse_poly3 - original$mse_poly3)) < 1e-10,
  max(abs(replay$mse_bs5 - original$mse_bs5)) < 1e-10,
  abs(sum(decomposition$delta_sse_bs5) - sum(original$delta_bs5_minus_poly3) * nrow(d)) < 1e-8
)
save_table(folds, "folds.csv")
save_table(decomposition, "decomposition.csv")
save_table(scenarios, "scenarios.csv")

# Deterministic leave-one-group-out CV. Only weighting changes between the
# first two estimates. Keep group-level errors private for singleton groups.
logo <- diagnose(NA_integer_, fold = id)
loss <- logo[c("poly3", "bs5", "ns5")]^2
by_group <- aggregate(loss, list(id = logo$fold), mean)
weights <- tabulate(logo$fold)
stopifnot(nrow(by_group) == 78L, sum(weights) == 506L, max(weights) == 132L)
estimates <- rbind(
  per_row = colMeans(loss),
  per_group = colMeans(by_group[-1]),
  largest = colMeans(loss[logo$role == "largest", ]),
  other_groups = colMeans(by_group[weights != max(weights), -1])
)
colnames(estimates) <- paste0("mse_", colnames(estimates))
save_table(data.frame(weighting = rownames(estimates), estimates), "logo.csv")
