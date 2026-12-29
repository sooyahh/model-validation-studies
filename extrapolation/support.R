# Called by mechanism.R. Each point is predicted once with its whole group held out.
mean_distance <- function(q, ref) {
  vapply(q, function(z) mean(sort(abs(ref - z), partial = 5)[1:5]), numeric(1))
}

support <- do.call(rbind, lapply(groups, function(i) {
  tr <- which(g != i)
  te <- which(g == i)
  # The nearest neighbor of each training case is itself (zero distance).
  # Remove exactly one zero even when several observations have equal distances.
  within_train <- vapply(x[tr], function(z) {
    mean(sort(abs(x[tr] - z), partial = c(1, 6))[2:6])
  }, numeric(1))
  gap <- mean_distance(x[te], x[tr])
  outside <- x[te] < min(x[tr]) | x[te] > max(x[tr])
  zone <- ifelse(outside, "outside", ifelse(gap <= median(within_train), "near", "far"))
  e <- curves(tr, te) - y[te]
  data.frame(population = if (i == big) "largest" else "others",
             zone, gap, p = e[, 1], s = e[, 2], row.names = NULL)
}))
stopifnot(nrow(support) == 506L)
# Only one non-target observation is outside. Pool it with the farther rows
# for reporting, retaining an explicit count of out-of-range predictions.
support$outside <- support$zone == "outside"
support$zone[support$population == "others" & support$zone != "near"] <- "far_or_outside"
cells <- split(support, list(support$population, support$zone), drop = TRUE)
table_by_distance <- do.call(rbind, lapply(cells, function(v) {
  data.frame(population = v$population[1], zone = v$zone[1], n = nrow(v), outside = sum(v$outside),
             mean_gap5 = mean(v$gap), bias_poly3 = mean(v$p), bias_bs5 = mean(v$s),
             over_poly3 = sum(v$p > 0), over_bs5 = sum(v$s > 0),
             mse_poly3 = mean(v$p^2), mse_bs5 = mean(v$s^2),
             delta_sse = sum(v$s^2 - v$p^2))
}))
save_csv(table_by_distance, "support")

# Summarize the 132 fixed targets at training quantiles. Pool the sparse upper
# bins for the plot. The paired residual analysis below excludes this tail.
cuts <- quantile(x[pool], (0:7) / 20, names = FALSE)
segment <- function(z) findInterval(z, cuts, left.open = TRUE) + as.integer(z == cuts[1])
profile <- do.call(rbind, lapply(0:8, function(k) {
  a <- target[segment(x[target]) == k]
  ref <- pool[segment(x[pool]) == k]
  pred <- curves(pool, a)
  err <- pred - y[a]
  data.frame(segment = k, n = length(a), training_n = length(ref), peer_n = sum(g[ref] == peer),
             mean_dis = mean(x[a]), nox = mean(y[a]), poly3 = mean(pred[, 1]),
             bs5 = mean(pred[, 2]), delta_sse = sum(err[, 2]^2 - err[, 1]^2))
}))
stopifnot(sum(profile$n) == length(target), sum(profile$training_n) == length(pool),
          min(profile$n) >= 5L, sum(profile$peer_n) == sizes[peer])
save_csv(profile, "distance_profile")

# Use the 374 training distances from the largest-group holdout to define bins.
# These cut points are only used for descriptive matching, never for fitting.
# For each comparison, predict BOTH members using the same curve trained
# without the two corresponding groups. Cache the 77 fits in memory.
pair_pred <- array(NA_real_, c(length(x), 2, length(groups)))
for (j in peers) {
  test <- which(g == big | g == j)
  pair_pred[test, , j] <- curves(which(g != big & g != j), test)
}
matched_bins <- function(n_bins, caliper = Inf) {
  limits <- quantile(x[pool], seq(0, 1, length.out = n_bins + 1L), names = FALSE)
  bin <- as.integer(cut(x, limits, include.lowest = TRUE))
  do.call(rbind, lapply(seq_len(n_bins), function(k) {
    a <- which(g == big & bin == k)
    cands <- which(g != big & bin == k)
    if (min(length(a), length(cands)) < 5L) return(NULL)
    # Five nearest comparison rows within the bin, with reuse across queries.
    matches <- lapply(a, function(i) {
      dist <- abs(x[cands] - x[i])
      pick <- order(dist, cands)[1:5]
      if (max(dist[pick]) > caliper) return(NULL)
      data.frame(i, j = cands[pick])
    })
    matched <- do.call(rbind, matches)
    if (is.null(matched) || nrow(matched) < 25L) return(NULL)
    i <- matched$i
    j <- matched$j
    bias <- function(idx, m) mean(pair_pred[cbind(idx, m, g[j])] - y[idx])
    data.frame(n_bins, max_gap = if (is.finite(caliper)) "0.05" else "bin_only",
               bin = k, left = limits[k], right = limits[k + 1],
               n_target = length(unique(i)), n_candidates = length(cands),
               n_controls = length(unique(j)), n_control_groups = length(unique(g[j])),
               mean_abs_distance = mean(abs(x[i] - x[j])),
               target_nox = mean(y[i]), control_nox = mean(y[j]),
               target_bias_poly3 = bias(i, 1), control_bias_poly3 = bias(j, 1),
               target_bias_bs5 = bias(i, 2), control_bias_bs5 = bias(j, 2))
  }))
}
matches <- rbind(matched_bins(20), matched_bins(10), matched_bins(30),
                 matched_bins(20, .05))
save_csv(matches, "matched_bins")
print(table_by_distance)
print(matches[matches$n_bins == 20 & matches$max_gap == "bin_only", ])
