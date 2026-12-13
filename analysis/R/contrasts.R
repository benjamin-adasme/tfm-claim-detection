# analysis/R/contrasts.R
# Contrastes lineales sobre réplicas bootstrap.

weights_plus_minus <- function(n, plus, minus) {
  stopifnot(length(plus) == n, length(minus) == n)
  if (any(plus & minus)) {
    stop("Las máscaras `plus` y `minus` se solapan.", call. = FALSE)
  }
  if (!any(plus) || !any(minus)) {
    stop("Las máscaras `plus` y `minus` deben tener al menos un TRUE.",
         call. = FALSE)
  }

  w <- rep(0, n)
  w[plus] <- 1 / sum(plus)
  w[minus] <- -1 / sum(minus)
  w
}

contrast_draws <- function(draws, observed, weights,
                           probs = c(0.025, 0.975),
                           null = 0,
                           equivalence_margin = NULL) {
  draws <- as.matrix(draws)
  if (ncol(draws) != length(weights)) {
    stop("`weights` debe tener una entrada por condición.", call. = FALSE)
  }

  values <- as.numeric(draws %*% weights)
  estimate <- sum(weights * observed)
  n <- length(values)
  se <- stats::sd(values)

  if (is.null(null)) {
    p_value <- NA_real_
    prop_gt_null <- NA_real_
  } else {
    p_low <- (sum(values <= null) + 1) / (n + 1)
    p_high <- (sum(values >= null) + 1) / (n + 1)
    p_value <- min(1, 2 * min(p_low, p_high))
    prop_gt_null <- mean(values > null)
  }

  out <- tibble::tibble(
    estimate = estimate,
    boot_mean = mean(values),
    boot_median = stats::median(values),
    boot_se = se,
    bias = mean(values) - estimate,
    ci_low = stats::quantile(values, probs = probs[1], names = FALSE),
    ci_high = stats::quantile(values, probs = probs[2], names = FALSE),
    p_value = p_value,
    prop_gt_null = prop_gt_null,
    n_draws = n,
    p_tost = NA_real_,
    equivalence_margin = NA_real_
  )

  if (!is.null(equivalence_margin)) {
    margin <- abs(equivalence_margin)
    p_low_eq <- (sum(values <= -margin) + 1) / (n + 1)
    p_high_eq <- (sum(values >= margin) + 1) / (n + 1)
    out$p_tost <- max(p_low_eq, p_high_eq)
    out$equivalence_margin <- margin
  }

  out
}

contrast_draws_masks <- function(draws, observed, plus, minus, ...) {
  weights <- weights_plus_minus(ncol(draws), plus, minus)
  contrast_draws(draws, observed, weights, ...)
}
