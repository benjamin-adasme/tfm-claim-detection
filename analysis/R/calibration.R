# analysis/R/calibration.R
# Métricas de calibración e incertidumbre para clasificación multiclase.

calibration_bin_breaks <- function(bins = 10L) {
  bins <- as.integer(bins)
  if (is.na(bins) || bins < 2L) {
    stop("`bins` debe ser un entero >= 2.", call. = FALSE)
  }
  seq(0, 1, length.out = bins + 1L)
}

calibration_bins <- function(truth, prob, bins = 10L,
                             labels = names(label_names)) {
  prob <- as.matrix(prob)
  if (is.null(colnames(prob))) {
    colnames(prob) <- labels
  }
  prob <- prob[, labels, drop = FALSE]

  ok <- !is.na(truth) & stats::complete.cases(prob)
  truth <- as.character(truth[ok])
  prob <- prob[ok, , drop = FALSE]
  n <- length(truth)

  empty_levels <- levels(cut(
    c(0, 1),
    breaks = calibration_bin_breaks(bins),
    include.lowest = TRUE,
    right = TRUE
  ))

  empty <- tibble::tibble(
    bin = factor(levels = empty_levels),
    n = integer(),
    mean_confidence = numeric(),
    accuracy = numeric(),
    gap = numeric()
  )

  if (n == 0L) {
    return(empty)
  }

  confidence <- apply(prob, 1, max)
  predicted <- labels[apply(prob, 1, which.max)]
  correct <- truth == predicted

  bin <- cut(
    confidence,
    breaks = calibration_bin_breaks(bins),
    include.lowest = TRUE,
    right = TRUE
  )

  out <- tibble::tibble(
    bin = bin,
    confidence = confidence,
    correct = as.numeric(correct)
  ) |>
    dplyr::group_by(bin, .drop = FALSE) |>
    dplyr::summarise(
      n = dplyr::n(),
      mean_confidence = mean(confidence),
      accuracy = mean(correct),
      .groups = "drop"
    ) |>
    dplyr::mutate(gap = accuracy - mean_confidence)

  out
}

calibration_metrics <- function(truth, prob, bins = 10L,
                                labels = names(label_names)) {
  tab <- calibration_bins(truth, prob, bins = bins, labels = labels)
  n <- sum(tab$n)

  if (n == 0L) {
    return(tibble::tibble(
      n_calibration = 0L,
      ece = NA_real_,
      mce = NA_real_,
      mean_confidence = NA_real_,
      mean_entropy = NA_real_
    ))
  }

  used <- tab[tab$n > 0, , drop = FALSE]

  eps <- 1e-15
  prob <- as.matrix(prob)
  if (is.null(colnames(prob))) {
    colnames(prob) <- labels
  }
  prob <- prob[, labels, drop = FALSE]
  ok <- !is.na(truth) & stats::complete.cases(prob)
  prob <- pmin(pmax(prob[ok, , drop = FALSE], eps), 1 - eps)
  entropy <- -rowSums(prob * log(prob))

  tibble::tibble(
    n_calibration = n,
    ece = sum((used$n / n) * abs(used$gap)),
    mce = max(abs(used$gap)),
    mean_confidence = mean(used$mean_confidence),
    mean_entropy = mean(entropy)
  )
}
