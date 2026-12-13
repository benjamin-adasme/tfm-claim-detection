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

calibration_row_data <- function(truth, prob, labels = names(label_names)) {
  prob <- as.matrix(prob)
  if (is.null(colnames(prob))) {
    colnames(prob) <- labels
  }
  prob <- prob[, labels, drop = FALSE]

  ok <- !is.na(truth) & stats::complete.cases(prob)
  truth <- as.character(truth[ok])
  prob <- prob[ok, , drop = FALSE]
  n <- length(truth)

  if (n == 0L) {
    return(tibble::tibble(
      y_true_code = character(),
      predicted_code = character(),
      confidence = numeric(),
      correct = logical(),
      p_true = numeric(),
      entropy = numeric(),
      brier_row = numeric()
    ))
  }

  confidence <- apply(prob, 1, max)
  predicted <- labels[apply(prob, 1, which.max)]
  correct <- truth == predicted
  class_index <- match(truth, labels)
  p_true <- prob[cbind(seq_len(n), class_index)]

  eps <- 1e-15
  prob_clipped <- pmin(pmax(prob, eps), 1 - eps)
  entropy <- -rowSums(prob_clipped * log(prob_clipped))

  one_hot <- matrix(
    0,
    nrow = n,
    ncol = length(labels),
    dimnames = list(NULL, labels)
  )
  one_hot[cbind(seq_len(n), class_index)] <- 1
  brier_row <- rowSums((prob - one_hot)^2)

  tibble::tibble(
    y_true_code = truth,
    predicted_code = predicted,
    confidence = confidence,
    correct = correct,
    p_true = p_true,
    entropy = entropy,
    brier_row = brier_row
  )
}

calibration_summary_rows <- function(rows) {
  n <- nrow(rows)

  if (n == 0L) {
    return(tibble::tibble(
      n = 0L,
      accuracy = NA_real_,
      mean_confidence = NA_real_,
      mean_p_true = NA_real_,
      mean_entropy = NA_real_,
      brier_score = NA_real_,
      overconfidence_gap = NA_real_,
      high_confidence_share = NA_real_,
      high_confidence_error_share = NA_real_
    ))
  }

  accuracy <- mean(rows$correct)
  mean_confidence <- mean(rows$confidence)
  errors <- rows$confidence[!rows$correct]

  tibble::tibble(
    n = n,
    accuracy = accuracy,
    mean_confidence = mean_confidence,
    mean_p_true = mean(rows$p_true),
    mean_entropy = mean(rows$entropy),
    brier_score = mean(rows$brier_row),
    overconfidence_gap = mean_confidence - accuracy,
    high_confidence_share = mean(rows$confidence >= 0.8),
    high_confidence_error_share = if (length(errors) > 0) {
      mean(errors >= 0.8)
    } else {
      NA_real_
    }
  )
}

calibration_binary_ece <- function(prob, outcome, bins = 10L) {
  ok <- !is.na(prob) & !is.na(outcome)
  prob <- prob[ok]
  outcome <- as.numeric(outcome[ok])

  if (length(prob) == 0L) {
    return(NA_real_)
  }

  bin <- cut(
    prob,
    breaks = calibration_bin_breaks(bins),
    include.lowest = TRUE,
    right = TRUE
  )

  tab <- tibble::tibble(bin = bin, prob = prob, outcome = outcome) |>
    dplyr::group_by(bin, .drop = FALSE) |>
    dplyr::summarise(
      n = dplyr::n(),
      mean_prob = mean(prob),
      mean_outcome = mean(outcome),
      .groups = "drop"
    ) |>
    dplyr::filter(n > 0)

  if (nrow(tab) == 0L) {
    return(NA_real_)
  }

  sum((tab$n / sum(tab$n)) * abs(tab$mean_outcome - tab$mean_prob))
}

calibration_classwise <- function(truth, prob, bins = 10L,
                                  labels = names(label_names)) {
  prob <- as.matrix(prob)
  if (is.null(colnames(prob))) {
    colnames(prob) <- labels
  }
  prob <- prob[, labels, drop = FALSE]

  ok <- !is.na(truth) & stats::complete.cases(prob)
  truth <- as.character(truth[ok])
  prob <- prob[ok, , drop = FALSE]

  purrr::map_dfr(labels, function(label_code) {
    outcome <- as.integer(truth == label_code)
    p_label <- prob[, label_code]
    n <- length(outcome)

    if (n == 0L) {
      return(tibble::tibble(
        label_code = label_code,
        label = unname(label_names[label_code]),
        n = 0L,
        accuracy = NA_real_,
        mean_p_true = NA_real_,
        gap = NA_real_,
        brier_class = NA_real_,
        ece_class = NA_real_
      ))
    }

    accuracy <- mean(outcome)
    mean_p_true <- mean(p_label)

    tibble::tibble(
      label_code = label_code,
      label = unname(label_names[label_code]),
      n = n,
      accuracy = accuracy,
      mean_p_true = mean_p_true,
      gap = accuracy - mean_p_true,
      brier_class = mean((p_label - outcome)^2),
      ece_class = calibration_binary_ece(p_label, outcome, bins = bins)
    )
  })
}

calibration_correctness <- function(truth, prob) {
  rows <- calibration_row_data(truth, prob)

  if (nrow(rows) == 0L) {
    return(tibble::tibble(
      correct = logical(),
      correct_label = character(),
      n = integer(),
      accuracy = numeric(),
      mean_confidence = numeric(),
      mean_p_true = numeric(),
      mean_entropy = numeric(),
      brier_score = numeric(),
      overconfidence_gap = numeric(),
      high_confidence_share = numeric(),
      high_confidence_error_share = numeric()
    ))
  }

  dplyr::bind_rows(
    calibration_summary_rows(rows[rows$correct, , drop = FALSE]) |>
      dplyr::mutate(correct = TRUE, .before = 1),
    calibration_summary_rows(rows[!rows$correct, , drop = FALSE]) |>
      dplyr::mutate(correct = FALSE, .before = 1)
  ) |>
    dplyr::mutate(
      correct_label = dplyr::if_else(correct, "acierto", "error"),
      .after = correct
    ) |>
    dplyr::arrange(dplyr::desc(correct))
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
