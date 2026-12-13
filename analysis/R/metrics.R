# analysis/R/metrics.R
# Funciones de evaluación multiclase compartidas por los scripts de análisis.

prob_matrix <- function(data, labels = names(label_names)) {
  cols <- paste0("p_", tolower(labels))
  m <- as.matrix(data[cols])
  colnames(m) <- labels
  m
}

classification_metrics <- function(truth, predicted, labels = names(label_names)) {
  ok <- !is.na(truth) & !is.na(predicted)
  truth <- factor(truth[ok], levels = labels)
  predicted <- factor(predicted[ok], levels = labels)
  n <- length(truth)

  if (n == 0L) {
    out <- tibble::tibble(
      n = 0L,
      accuracy = NA_real_,
      balanced_accuracy = NA_real_,
      macro_f1 = NA_real_
    )
    for (label in labels) {
      out[[paste0("precision_", label)]] <- NA_real_
      out[[paste0("recall_", label)]] <- NA_real_
      out[[paste0("f1_", label)]] <- NA_real_
      out[[paste0("support_", label)]] <- NA_integer_
    }
    return(out)
  }

  cm <- table(truth, predicted)
  tp <- diag(cm)
  fp <- colSums(cm) - tp
  fn <- rowSums(cm) - tp

  precision <- ifelse(tp + fp > 0, tp / (tp + fp), 0)
  recall <- ifelse(tp + fn > 0, tp / (tp + fn), 0)
  f1 <- ifelse(
    precision + recall > 0,
    2 * precision * recall / (precision + recall),
    0
  )
  support <- rowSums(cm)

  out <- tibble::tibble(
    n = n,
    accuracy = mean(truth == predicted),
    balanced_accuracy = mean(recall),
    macro_f1 = mean(f1)
  )

  for (i in seq_along(labels)) {
    out[[paste0("precision_", labels[i])]] <- unname(precision[i])
    out[[paste0("recall_", labels[i])]] <- unname(recall[i])
    out[[paste0("f1_", labels[i])]] <- unname(f1[i])
    out[[paste0("support_", labels[i])]] <- as.integer(support[i])
  }

  out
}

per_class_metrics <- function(truth, predicted, labels = names(label_names)) {
  ok <- !is.na(truth) & !is.na(predicted)
  truth <- factor(truth[ok], levels = labels)
  predicted <- factor(predicted[ok], levels = labels)

  if (length(truth) == 0L) {
    return(tibble::tibble(
      label_code = labels,
      support = NA_integer_,
      predicted_n = NA_integer_,
      precision = NA_real_,
      recall = NA_real_,
      f1 = NA_real_
    ))
  }

  cm <- table(truth, predicted)
  tp <- diag(cm)
  fp <- colSums(cm) - tp
  fn <- rowSums(cm) - tp

  precision <- ifelse(tp + fp > 0, tp / (tp + fp), 0)
  recall <- ifelse(tp + fn > 0, tp / (tp + fn), 0)
  f1 <- ifelse(
    precision + recall > 0,
    2 * precision * recall / (precision + recall),
    0
  )

  tibble::tibble(
    label_code = labels,
    support = as.integer(rowSums(cm)),
    predicted_n = as.integer(colSums(cm)),
    precision = as.numeric(precision),
    recall = as.numeric(recall),
    f1 = as.numeric(f1)
  )
}

probability_metrics <- function(truth, prob, labels = names(label_names)) {
  prob <- as.matrix(prob)
  if (is.null(colnames(prob))) {
    colnames(prob) <- labels
  }
  prob <- prob[, labels, drop = FALSE]

  ok <- !is.na(truth) & stats::complete.cases(prob)
  truth <- factor(truth[ok], levels = labels)
  prob <- prob[ok, , drop = FALSE]
  n <- length(truth)

  if (n == 0L) {
    return(tibble::tibble(
      n_prob = 0L,
      brier_score = NA_real_,
      log_loss = NA_real_,
      mean_confidence = NA_real_,
      mean_entropy = NA_real_
    ))
  }

  eps <- 1e-15
  prob_clipped <- pmin(pmax(prob, eps), 1 - eps)
  one_hot <- matrix(
    0,
    nrow = n,
    ncol = length(labels),
    dimnames = list(NULL, labels)
  )
  one_hot[cbind(seq_len(n), as.integer(truth))] <- 1

  brier_score <- mean(rowSums((prob - one_hot)^2))
  p_true <- prob_clipped[cbind(seq_len(n), as.integer(truth))]
  log_loss <- -mean(log(p_true))
  mean_confidence <- mean(apply(prob, 1, max))
  entropy <- -rowSums(prob_clipped * log(prob_clipped))
  mean_entropy <- mean(entropy)

  tibble::tibble(
    n_prob = n,
    brier_score = brier_score,
    log_loss = log_loss,
    mean_confidence = mean_confidence,
    mean_entropy = mean_entropy
  )
}

summarise_performance <- function(data, ...) {
  grouped <- dplyr::group_by(data, ...)

  compute <- function(x) {
    dplyr::bind_cols(
      classification_metrics(x$y_true_code, x$y_pred_code),
      probability_metrics(x$y_true_code, prob_matrix(x))
    )
  }

  if (length(dplyr::group_vars(grouped)) == 0L) {
    return(compute(data))
  }

  grouped |>
    dplyr::group_modify(~ compute(.x)) |>
    dplyr::ungroup()
}

confusion_counts <- function(truth, predicted, labels = names(label_names)) {
  ok <- !is.na(truth) & !is.na(predicted)
  truth <- factor(truth[ok], levels = labels)
  predicted <- factor(predicted[ok], levels = labels)

  tab <- as.data.frame(
    table(truth = truth, predicted = predicted),
    responseName = "n",
    stringsAsFactors = FALSE
  )

  tab |>
    dplyr::group_by(truth) |>
    dplyr::mutate(prop_within_truth = n / sum(n)) |>
    dplyr::ungroup()
}
