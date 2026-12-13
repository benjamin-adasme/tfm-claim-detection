# analysis/R/03_bootstrap.R
# Bootstrap pareado por unidad (cluster o claim) para métricas multiclase.
# Este script define funciones; no lanza el bootstrap al sourcearse.
#
# Método:
# - Remuestrea unidades (cluster_id por defecto) con reemplazo, manteniendo
#   la estructura pareada entre condiciones (mismas unidades en todas).
# - En cada réplica recalcula accuracy, balanced accuracy y macro-F1.
# - Genera IC percentiles por condición y diferencias pareadas entre todas
#   las condiciones, con p-valor bootstrap y ajuste BH.
#
# Uso:
#   Rscript scripts/run_bootstrap.R
#   TFM_RUN_ID=robustness TFM_BOOTSTRAP_B=5000 Rscript scripts/run_bootstrap.R

## Utilidades internas ---------------------------------------------------

bootstrap_cell_labels <- function(labels = names(label_names)) {
  as.vector(t(outer(labels, labels, paste, sep = "_")))
}

# `counts` tiene una fila por condición/replica y 16 columnas en orden
# truth-major: A_A, A_B, ..., B_A, ...
metrics_from_counts <- function(counts, labels = names(label_names)) {
  counts <- as.matrix(counts)
  k <- length(labels)

  if (ncol(counts) != k * k) {
    stop("`counts` debe tener ", k * k, " columnas.", call. = FALSE)
  }

  n <- nrow(counts)
  totals <- rowSums(counts)

  tp <- matrix(0, nrow = n, ncol = k)
  support <- matrix(0, nrow = n, ncol = k)
  predicted <- matrix(0, nrow = n, ncol = k)

  for (i in seq_len(k)) {
    tp[, i] <- counts[, (i - 1L) * k + i]
    support[, i] <- rowSums(
      counts[, ((i - 1L) * k + 1L):(i * k), drop = FALSE]
    )
    predicted[, i] <- rowSums(
      counts[, i + (0L:(k - 1L)) * k, drop = FALSE]
    )
  }

  precision <- ifelse(predicted > 0, tp / predicted, 0)
  recall <- ifelse(support > 0, tp / support, 0)
  f1 <- ifelse(
    precision + recall > 0,
    2 * precision * recall / (precision + recall),
    0
  )

  cbind(
    accuracy = ifelse(totals > 0, rowSums(tp) / totals, NA_real_),
    balanced_accuracy = rowMeans(recall),
    macro_f1 = rowMeans(f1)
  )
}

# Convierte una matriz [replica, condicion * celda] en una lista de matrices
# [replica, condicion], una por metrica.
metrics_from_weighted_counts <- function(weighted, n_draws, n_conditions,
                                         n_cells,
                                         labels = names(label_names)) {
  counts_array <- array(
    as.numeric(weighted),
    dim = c(n_draws, n_cells, n_conditions)
  )
  counts_array <- aperm(counts_array, perm = c(1, 3, 2))
  counts_flat <- matrix(
    counts_array,
    nrow = n_draws * n_conditions,
    ncol = n_cells
  )

  chunk_metrics <- metrics_from_counts(counts_flat, labels = labels)

  lapply(
    stats::setNames(colnames(chunk_metrics), colnames(chunk_metrics)),
    function(metric) {
      matrix(
        chunk_metrics[, metric],
        nrow = n_draws,
        ncol = n_conditions
      )
    }
  )
}

build_bootstrap_counts <- function(data, unit = c("cluster", "claim"),
                                   labels = names(label_names)) {
  unit <- match.arg(unit)
  unit_col <- if (unit == "cluster") "cluster_id" else "claim_id"

  required <- c(unit_col, "condition_key", "y_true_code", "y_pred_code")
  missing <- setdiff(required, names(data))
  if (length(missing) > 0) {
    stop("Faltan columnas para el bootstrap: ", paste(missing, collapse = ", "), ".",
         call. = FALSE)
  }

  data <- data[
    !is.na(data$y_true_code) &
      !is.na(data$y_pred_code) &
      !is.na(data$condition_key) &
      !is.na(data[[unit_col]]),
    ,
    drop = FALSE
  ]

  unit_levels <- sort(unique(data[[unit_col]]))
  condition_levels <- sort(unique(data$condition_key))
  cell_labels <- bootstrap_cell_labels(labels)

  data$.bootstrap_unit <- factor(data[[unit_col]], levels = unit_levels)
  data$.bootstrap_condition <- factor(
    data$condition_key,
    levels = condition_levels
  )
  data$.bootstrap_cell <- factor(
    paste(data$y_true_code, data$y_pred_code, sep = "_"),
    levels = cell_labels
  )

  tab <- xtabs(
    ~ .bootstrap_unit + .bootstrap_condition + .bootstrap_cell,
    data = data,
    drop.unused.levels = FALSE
  )

  # Queremos columnas condiciones x celdas: [unit, cell, condition].
  counts <- matrix(
    aperm(tab, perm = c(1, 3, 2)),
    nrow = length(unit_levels)
  )

  list(
    counts = counts,
    unit_levels = unit_levels,
    condition_levels = condition_levels,
    cell_labels = cell_labels,
    unit = unit,
    n_units = length(unit_levels),
    n_conditions = length(condition_levels),
    n_cells = length(cell_labels)
  )
}

bootstrap_condition_info <- function(data) {
  data |>
    dplyr::distinct(
      condition_key,
      model_id,
      family,
      size,
      adaptation,
      evidence_condition,
      perturbation,
      experiment_type
    ) |>
    dplyr::arrange(condition_key)
}

summarise_bootstrap_metrics <- function(draws, observed, condition_info,
                                        probs = c(0.025, 0.975)) {
  purrr::imap_dfr(draws, function(values, metric) {
    observed_metric <- as.numeric(observed[, metric])
    boot_mean <- colMeans(values)

    tibble::tibble(
      condition_key = condition_info$condition_key,
      model_id = condition_info$model_id,
      family = condition_info$family,
      size = condition_info$size,
      adaptation = condition_info$adaptation,
      evidence_condition = condition_info$evidence_condition,
      perturbation = condition_info$perturbation,
      experiment_type = condition_info$experiment_type,
      metric = metric,
      observed = observed_metric,
      boot_mean = boot_mean,
      boot_median = apply(values, 2, stats::median),
      boot_se = apply(values, 2, stats::sd),
      bias = boot_mean - observed_metric,
      ci_low = apply(values, 2, stats::quantile, probs = probs[1]),
      ci_high = apply(values, 2, stats::quantile, probs = probs[2])
    )
  })
}

bootstrap_pairwise_metric <- function(draws, observed, condition_info,
                                      metric, probs = c(0.025, 0.975)) {
  pairs <- utils::combn(seq_len(nrow(condition_info)), 2)
  i <- pairs[1, ]
  j <- pairs[2, ]

  diff <- draws[, i, drop = FALSE] - draws[, j, drop = FALSE]

  boot_mean <- colMeans(diff)
  boot_median <- apply(diff, 2, stats::median)
  boot_se <- apply(diff, 2, stats::sd)
  ci_low <- apply(diff, 2, stats::quantile, probs = probs[1], names = FALSE)
  ci_high <- apply(diff, 2, stats::quantile, probs = probs[2], names = FALSE)

  n_draws <- nrow(diff)
  p_low <- (colSums(diff <= 0) + 1) / (n_draws + 1)
  p_high <- (colSums(diff >= 0) + 1) / (n_draws + 1)
  p_two_sided <- pmin(1, 2 * pmin(p_low, p_high))
  p_adjusted <- stats::p.adjust(p_two_sided, method = "BH")

  obs_a <- as.numeric(observed[i, metric])
  obs_b <- as.numeric(observed[j, metric])

  tibble::tibble(
    metric = metric,
    condition_a = condition_info$condition_key[i],
    model_id_a = condition_info$model_id[i],
    family_a = condition_info$family[i],
    size_a = condition_info$size[i],
    adaptation_a = condition_info$adaptation[i],
    evidence_condition_a = condition_info$evidence_condition[i],
    perturbation_a = condition_info$perturbation[i],
    condition_b = condition_info$condition_key[j],
    model_id_b = condition_info$model_id[j],
    family_b = condition_info$family[j],
    size_b = condition_info$size[j],
    adaptation_b = condition_info$adaptation[j],
    evidence_condition_b = condition_info$evidence_condition[j],
    perturbation_b = condition_info$perturbation[j],
    observed_a = obs_a,
    observed_b = obs_b,
    observed_diff = obs_a - obs_b,
    boot_mean_diff = boot_mean,
    boot_median_diff = boot_median,
    boot_se = boot_se,
    ci_low = ci_low,
    ci_high = ci_high,
    prop_a_gt_b = colMeans(diff > 0),
    p_two_sided = p_two_sided,
    p_adjusted = p_adjusted
  )
}

## Entrada principal -----------------------------------------------------

run_bootstrap <- function(data = predictions,
                          run = run_id,
                          B = 5000L,
                          seed = NULL,
                          unit = c("cluster", "claim"),
                          chunk_size = 250L,
                          probs = c(0.025, 0.975),
                          write = TRUE,
                          save_draws = TRUE) {
  unit <- match.arg(unit)
  B <- as.integer(B)
  chunk_size <- as.integer(chunk_size)

  if (is.na(B) || B < 1L) {
    stop("B debe ser un entero positivo.", call. = FALSE)
  }
  if (is.na(chunk_size) || chunk_size < 1L) {
    stop("chunk_size debe ser un entero positivo.", call. = FALSE)
  }
  if (is.null(seed)) {
    seed <- get("seed", envir = .GlobalEnv)
  }
  seed <- as.integer(seed)

  labels <- names(label_names)
  built <- build_bootstrap_counts(data, unit = unit, labels = labels)

  condition_info <- bootstrap_condition_info(data)
  if (anyDuplicated(condition_info$condition_key)) {
    stop("Hay condition_key con metadatos inconsistentes.", call. = FALSE)
  }

  condition_info <- condition_info[
    match(built$condition_levels, condition_info$condition_key),
    ,
    drop = FALSE
  ]
  rownames(condition_info) <- NULL

  if (anyNA(condition_info$condition_key)) {
    stop("Las condiciones del bootstrap no coinciden con sus metadatos.",
         call. = FALSE)
  }

  counts <- built$counts
  n_units <- built$n_units
  n_conditions <- built$n_conditions
  n_cells <- built$n_cells

  observed_counts <- matrix(
    colSums(counts),
    nrow = n_conditions,
    ncol = n_cells,
    byrow = TRUE
  )
  observed <- metrics_from_counts(observed_counts, labels = labels)
  rownames(observed) <- built$condition_levels

  metric_names <- colnames(observed)
  boot_draws <- lapply(
    stats::setNames(metric_names, metric_names),
    function(x) matrix(NA_real_, nrow = B, ncol = n_conditions)
  )

  started <- Sys.time()
  set.seed(seed)

  for (start in seq.int(1L, B, by = chunk_size)) {
    b <- min(chunk_size, B - start + 1L)

    weights <- matrix(0, nrow = b, ncol = n_units)
    for (i in seq_len(b)) {
      sampled <- sample.int(n_units, n_units, replace = TRUE)
      weights[i, ] <- tabulate(sampled, nbins = n_units)
    }

    all_counts <- weights %*% counts

    chunk_metrics <- metrics_from_weighted_counts(
      all_counts,
      n_draws = b,
      n_conditions = n_conditions,
      n_cells = n_cells,
      labels = labels
    )

    for (metric in metric_names) {
      boot_draws[[metric]][start:(start + b - 1L), ] <- chunk_metrics[[metric]]
    }
  }

  elapsed_draws <- as.numeric(difftime(Sys.time(), started, units = "secs"))

  for (metric in metric_names) {
    colnames(boot_draws[[metric]]) <- built$condition_levels
  }

  condition_metrics <- summarise_bootstrap_metrics(
    draws = boot_draws,
    observed = observed,
    condition_info = condition_info,
    probs = probs
  )

  pairwise <- purrr::map_dfr(
    metric_names,
    ~ bootstrap_pairwise_metric(
      draws = boot_draws[[.x]],
      observed = observed,
      condition_info = condition_info,
      metric = .x,
      probs = probs
    )
  )

  run_label <- unique(data$run_id)
  if (length(run_label) != 1L) {
    run_label <- run
  }

  elapsed <- as.numeric(difftime(Sys.time(), started, units = "secs"))

  manifest <- list(
    schema_version = "v1",
    run_id = run_label,
    run_dir = run,
    generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    B = B,
    seed = seed,
    unit = unit,
    chunk_size = chunk_size,
    n_units = n_units,
    n_conditions = n_conditions,
    n_predictions = nrow(data),
    metrics = metric_names,
    ci_probs = probs,
    elapsed_seconds = elapsed,
    elapsed_draws_seconds = elapsed_draws
  )

  if (write) {
    readr::write_csv(
      condition_metrics,
      out_path("03_bootstrap_condition_metrics.csv", subdir = "tables", run = run),
      na = ""
    )
    readr::write_csv(
      pairwise,
      out_path("03_bootstrap_pairwise.csv", subdir = "tables", run = run),
      na = ""
    )

    jsonlite::write_json(
      manifest,
      out_path("03_bootstrap_manifest.json", subdir = "logs", run = run),
      pretty = TRUE,
      auto_unbox = TRUE
    )

    if (save_draws) {
      saveRDS(
        list(
          manifest = manifest,
          condition_info = condition_info,
          observed = observed,
          draws = boot_draws
        ),
        out_path(sprintf("03_bootstrap_draws_%s.rds", run), subdir = "cache", run = run)
      )
    }
  }

  message(sprintf(
    "Bootstrap %s: B=%d, unidades=%d, condiciones=%d, %.1f s.",
    unit, B, n_units, n_conditions, elapsed
  ))

  invisible(list(
    manifest = manifest,
    condition_info = condition_info,
    observed = observed,
    draws = boot_draws,
    condition_metrics = condition_metrics,
    pairwise = pairwise
  ))
}
