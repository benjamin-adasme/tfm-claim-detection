# analysis/R/05_robustness.R
# Análisis de robustez: estabilidad y degradación frente a perturbaciones
# de orden y cantidad de evidencia, usando el run principal (E1) como base.

if (!identical(run_id, "robustness")) {
  message("05_robustness.R: se omite (solo aplica al run de robustez).")
} else {
  B <- as.integer(Sys.getenv("TFM_ROBUSTNESS_B", unset = "5000"))
  chunk_size <- as.integer(Sys.getenv("TFM_ROBUSTNESS_CHUNK", unset = "250"))
  robustness_seed <- as.integer(Sys.getenv(
    "TFM_ROBUSTNESS_SEED",
    unset = as.character(seed)
  ))

  if (is.na(B) || B < 1L) stop("TFM_ROBUSTNESS_B no válido.", call. = FALSE)
  if (is.na(chunk_size) || chunk_size < 1L) {
    stop("TFM_ROBUSTNESS_CHUNK no válido.", call. = FALSE)
  }

  labels <- names(label_names)
  probability_columns <- function(suffix) {
    paste0("p_", tolower(labels), "_", suffix)
  }
  row_entropy <- function(prob) {
    prob <- pmax(as.matrix(prob), 1e-15)
    -rowSums(prob * log(prob))
  }

  ensure_n_qa <- function(predictions) {
    if (!all(is.na(predictions$n_qa))) {
      return(predictions)
    }

    evidence_path <- fs::path(
      repo_root, "data", "experiments", "constructed_evidence.json"
    )
    if (!fs::file_exists(evidence_path)) {
      stop(
        "Falta n_qa en el export y no existe ", evidence_path,
        call. = FALSE
      )
    }

    evidence <- jsonlite::fromJSON(evidence_path, simplifyVector = FALSE)
    qa <- tibble::tibble(
      claim_id = vapply(
        evidence, function(x) x$claim_id, character(1)
      ),
      evidence_condition = vapply(
        evidence, function(x) x$evidence_condition, character(1)
      ),
      n_qa_evidence = vapply(
        evidence, function(x) length(x$evidence$qa_pairs), integer(1)
      )
    ) |>
      dplyr::distinct()

    predictions |>
      dplyr::left_join(
        qa,
        by = c("claim_id", "evidence_condition")
      ) |>
      dplyr::mutate(
        n_qa = dplyr::coalesce(n_qa, n_qa_evidence)
      ) |>
      dplyr::select(-n_qa_evidence)
  }

  ## Emparejamiento baseline (full E1) vs robustez -----------------------
  full_run <- read_analysis_run("full")
  full_predictions <- ensure_n_qa(full_run$predictions)

  baseline <- full_predictions |>
    dplyr::filter(evidence_condition == "E1", perturbation == "none") |>
    dplyr::select(
      claim_id, model_id, adaptation, cluster_id,
      y_true_code, y_pred_code, is_correct, predicted_confidence,
      n_qa_base = n_qa,
      dplyr::all_of(paste0("p_", tolower(labels)))
    )

  robustness <- predictions |>
    dplyr::select(
      claim_id, model_id, adaptation, cluster_id, condition_key,
      perturbation, experiment_type, family, size, evidence_condition,
      n_qa_pert = n_qa,
      y_true_code, y_pred_code, is_correct, predicted_confidence,
      dplyr::all_of(paste0("p_", tolower(labels)))
    )

  merged <- dplyr::inner_join(
    robustness,
    baseline,
    by = c("claim_id", "model_id", "adaptation"),
    suffix = c("_pert", "_base")
  )

  if (nrow(merged) != nrow(robustness)) {
    stop(
      "No todas las predicciones de robustez tienen baseline E1: ",
      nrow(merged) - nrow(robustness), " sin emparejar.",
      call. = FALSE
    )
  }
  if (!all(merged$cluster_id_pert == merged$cluster_id_base)) {
    stop("cluster_id inconsistente entre baseline y robustez.", call. = FALSE)
  }
  if (!all(merged$y_true_code_pert == merged$y_true_code_base)) {
    stop("y_true_code inconsistente entre baseline y robustez.", call. = FALSE)
  }
  if (anyNA(merged$n_qa_base) || anyNA(merged$n_qa_pert)) {
    stop("n_qa incompleto tras el emparejamiento.", call. = FALSE)
  }
  if (any(merged$n_qa_pert > merged$n_qa_base)) {
    stop("n_qa perturbado mayor que el baseline.", call. = FALSE)
  }

  order_perturbations <- c("order:inverse", "order:random")
  if (any(
    merged$perturbation %in% order_perturbations &
      merged$n_qa_pert != merged$n_qa_base
  )) {
    stop(
      "Las perturbaciones de orden cambian n_qa respecto al baseline.",
      call. = FALSE
    )
  }

  merged$stable <- as.integer(merged$y_pred_code_pert == merged$y_pred_code_base)
  merged$correct_base <- as.integer(merged$is_correct_base)
  merged$correct_pert <- as.integer(merged$is_correct_pert)
  merged$both_correct <- merged$correct_base * merged$correct_pert
  merged$entropy_base <- row_entropy(merged[probability_columns("base")])
  merged$entropy_pert <- row_entropy(merged[probability_columns("pert")])

  ## Una pasada completa de bootstrap ------------------------------------
  run_bootstrap_pass <- function(data, min_nqa = 0L) {
    pass_started <- Sys.time()

    pass_data <- data
    if (min_nqa > 0L) {
      pass_data <- dplyr::filter(pass_data, n_qa_base >= min_nqa)
    }
    if (nrow(pass_data) == 0L) {
      stop(
        "La sensibilidad con n_qa >= ", min_nqa, " no deja observaciones.",
        call. = FALSE
      )
    }

    df_base <- tibble::tibble(
      cluster_id = pass_data$cluster_id_pert,
      condition_key = pass_data$condition_key,
      y_true_code = pass_data$y_true_code_base,
      y_pred_code = pass_data$y_pred_code_base
    )
    df_pert <- tibble::tibble(
      cluster_id = pass_data$cluster_id_pert,
      condition_key = pass_data$condition_key,
      y_true_code = pass_data$y_true_code_pert,
      y_pred_code = pass_data$y_pred_code_pert
    )

    built_base <- build_bootstrap_counts(
      df_base, unit = "cluster", labels = labels
    )
    built_pert <- build_bootstrap_counts(
      df_pert, unit = "cluster", labels = labels
    )

    if (!identical(built_base$condition_levels, built_pert$condition_levels)) {
      stop("Las condiciones base y perturbadas no coinciden.", call. = FALSE)
    }

    unit_levels <- built_base$unit_levels
    condition_levels <- built_base$condition_levels
    n_units <- length(unit_levels)
    n_conditions <- length(condition_levels)
    n_cells <- length(bootstrap_cell_labels(labels))

    counts_base <- built_base$counts
    counts_pert <- built_pert$counts

    pass_data$.unit <- factor(pass_data$cluster_id_pert, levels = unit_levels)
    pass_data$.condition <- factor(
      pass_data$condition_key, levels = condition_levels
    )

    sum_by_unit_condition <- function(values) {
      pass_data$.value <- as.numeric(values)
      tab <- xtabs(.value ~ .unit + .condition, data = pass_data)
      matrix(
        as.numeric(tab),
        nrow = n_units,
        ncol = n_conditions
      )
    }

    stable_num <- sum_by_unit_condition(pass_data$stable)
    both_correct_num <- sum_by_unit_condition(pass_data$both_correct)
    n_mat <- sum_by_unit_condition(rep(1, nrow(pass_data)))
    confidence_base_num <- sum_by_unit_condition(
      pass_data$predicted_confidence_base
    )
    confidence_pert_num <- sum_by_unit_condition(
      pass_data$predicted_confidence_pert
    )
    entropy_base_num <- sum_by_unit_condition(pass_data$entropy_base)
    entropy_pert_num <- sum_by_unit_condition(pass_data$entropy_pert)

    observed_counts_base <- matrix(
      colSums(counts_base),
      nrow = n_conditions,
      ncol = n_cells,
      byrow = TRUE
    )
    observed_counts_pert <- matrix(
      colSums(counts_pert),
      nrow = n_conditions,
      ncol = n_cells,
      byrow = TRUE
    )

    observed_base <- metrics_from_counts(observed_counts_base, labels = labels)
    observed_pert <- metrics_from_counts(observed_counts_pert, labels = labels)

    n_total <- colSums(n_mat)
    if (any(n_total == 0)) {
      stop(
        "Hay condiciones sin observaciones tras filtrar n_qa: ",
        paste(condition_levels[n_total == 0], collapse = ", "),
        call. = FALSE
      )
    }

    observed <- cbind(
      accuracy_base = observed_base[, "accuracy"],
      macro_f1_base = observed_base[, "macro_f1"],
      accuracy_pert = observed_pert[, "accuracy"],
      macro_f1_pert = observed_pert[, "macro_f1"],
      delta_accuracy = observed_pert[, "accuracy"] - observed_base[, "accuracy"],
      delta_macro_f1 = observed_pert[, "macro_f1"] - observed_base[, "macro_f1"],
      stability = colSums(stable_num) / n_total,
      both_correct = colSums(both_correct_num) / n_total,
      mean_confidence_base = colSums(confidence_base_num) / n_total,
      mean_confidence_pert = colSums(confidence_pert_num) / n_total,
      mean_entropy_base = colSums(entropy_base_num) / n_total,
      mean_entropy_pert = colSums(entropy_pert_num) / n_total
    )
    observed <- cbind(
      observed,
      delta_confidence = observed[, "mean_confidence_pert"] -
        observed[, "mean_confidence_base"],
      delta_entropy = observed[, "mean_entropy_pert"] -
        observed[, "mean_entropy_base"]
    )
    rownames(observed) <- condition_levels

    metric_names <- colnames(observed)
    boot_draws <- lapply(
      stats::setNames(metric_names, metric_names),
      function(x) matrix(NA_real_, nrow = B, ncol = n_conditions)
    )

    set.seed(robustness_seed)
    started <- Sys.time()

    for (start in seq.int(1L, B, by = chunk_size)) {
      b <- min(chunk_size, B - start + 1L)

      weights <- matrix(0, nrow = b, ncol = n_units)
      for (i in seq_len(b)) {
        sampled <- sample.int(n_units, n_units, replace = TRUE)
        weights[i, ] <- tabulate(sampled, nbins = n_units)
      }

      base_metrics <- metrics_from_weighted_counts(
        weights %*% counts_base,
        n_draws = b,
        n_conditions = n_conditions,
        n_cells = n_cells,
        labels = labels
      )
      pert_metrics <- metrics_from_weighted_counts(
        weights %*% counts_pert,
        n_draws = b,
        n_conditions = n_conditions,
        n_cells = n_cells,
        labels = labels
      )

      denominator <- weights %*% n_mat
      stability <- (weights %*% stable_num) / denominator
      both_correct <- (weights %*% both_correct_num) / denominator
      confidence_base <- (weights %*% confidence_base_num) / denominator
      confidence_pert <- (weights %*% confidence_pert_num) / denominator
      entropy_base <- (weights %*% entropy_base_num) / denominator
      entropy_pert <- (weights %*% entropy_pert_num) / denominator

      draws_chunk <- list(
        accuracy_base = base_metrics$accuracy,
        macro_f1_base = base_metrics$macro_f1,
        accuracy_pert = pert_metrics$accuracy,
        macro_f1_pert = pert_metrics$macro_f1,
        delta_accuracy = pert_metrics$accuracy - base_metrics$accuracy,
        delta_macro_f1 = pert_metrics$macro_f1 - base_metrics$macro_f1,
        stability = stability,
        both_correct = both_correct,
        mean_confidence_base = confidence_base,
        mean_confidence_pert = confidence_pert,
        mean_entropy_base = entropy_base,
        mean_entropy_pert = entropy_pert,
        delta_confidence = confidence_pert - confidence_base,
        delta_entropy = entropy_pert - entropy_base
      )

      for (metric in metric_names) {
        boot_draws[[metric]][start:(start + b - 1L), ] <- draws_chunk[[metric]]
      }
    }

    elapsed_draws <- as.numeric(difftime(Sys.time(), started, units = "secs"))

    for (metric in metric_names) {
      colnames(boot_draws[[metric]]) <- condition_levels
    }

    condition_info <- pass_data |>
      dplyr::distinct(
        condition_key, model_id, family, size, adaptation,
        evidence_condition, perturbation, experiment_type
      ) |>
      dplyr::arrange(condition_key)

    condition_info <- condition_info[
      match(condition_levels, condition_info$condition_key),
      ,
      drop = FALSE
    ]
    rownames(condition_info) <- NULL

    if (anyNA(condition_info$condition_key)) {
      stop("Metadatos de condición incompletos en robustez.", call. = FALSE)
    }

    condition_metrics <- summarise_bootstrap_metrics(
      draws = boot_draws,
      observed = observed,
      condition_info = condition_info
    )

    ## Comparaciones entre perturbaciones dentro de modelo × adaptación --
    pairwise_metrics <- c(
      "stability", "delta_macro_f1", "delta_accuracy", "both_correct"
    )
    groups <- condition_info |>
      dplyr::distinct(model_id, adaptation) |>
      dplyr::arrange(model_id, adaptation)

    pairwise_rows <- list()
    for (i in seq_len(nrow(groups))) {
      idx <- which(
        condition_info$model_id == groups$model_id[i] &
          condition_info$adaptation == groups$adaptation[i]
      )
      info_i <- condition_info[idx, , drop = FALSE]
      observed_i <- observed[idx, , drop = FALSE]

      for (metric in pairwise_metrics) {
        pairwise_rows[[length(pairwise_rows) + 1L]] <- bootstrap_pairwise_metric(
          draws = boot_draws[[metric]][, idx, drop = FALSE],
          observed = observed_i,
          condition_info = info_i,
          metric = metric
        )
      }
    }

    pairwise <- dplyr::bind_rows(pairwise_rows)

    ## Matrices de transición -------------------------------------------
    transition_by_model <- pass_data |>
      dplyr::count(
        perturbation, model_id, adaptation,
        pred_base = y_pred_code_base,
        pred_pert = y_pred_code_pert,
        name = "n"
      ) |>
      dplyr::group_by(perturbation, model_id, adaptation, pred_base) |>
      dplyr::mutate(prop_within_pred_base = n / sum(n)) |>
      dplyr::ungroup() |>
      dplyr::arrange(perturbation, model_id, adaptation, pred_base, pred_pert)

    transition_overall <- pass_data |>
      dplyr::count(
        perturbation, pred_base = y_pred_code_base,
        pred_pert = y_pred_code_pert, name = "n"
      ) |>
      dplyr::group_by(perturbation, pred_base) |>
      dplyr::mutate(prop_within_pred_base = n / sum(n)) |>
      dplyr::ungroup() |>
      dplyr::arrange(perturbation, pred_base, pred_pert)

    ## Hipótesis H6 / H7 -------------------------------------------------
    mask_weights <- function(mask) {
      w <- as.numeric(mask)
      w / sum(w)
    }

    hypothesis_row <- function(name, description, metric, weights,
                               null = 0) {
      ct <- contrast_draws(
        draws = boot_draws[[metric]],
        observed = observed[, metric],
        weights = weights,
        null = null
      )
      tibble::tibble(
        hypothesis = name,
        description = description,
        metric = metric,
        estimate = ct$estimate,
        ci_low = ct$ci_low,
        ci_high = ct$ci_high,
        p_value = ct$p_value,
        method = "bootstrap robustez",
        n_draws = ct$n_draws
      )
    }

    order_inverse <- condition_info$perturbation == "order:inverse"
    order_random <- condition_info$perturbation == "order:random"
    quantity_25 <- condition_info$perturbation == "quantity:0.25"
    quantity_50 <- condition_info$perturbation == "quantity:0.50"

    robustness_hypotheses <- dplyr::bind_rows(
      hypothesis_row(
        "H6_order_inverse_delta_f1",
        "Cambio sistemático de macro-F1 con orden inverso",
        "delta_macro_f1", mask_weights(order_inverse)
      ),
      hypothesis_row(
        "H6_order_random_delta_f1",
        "Cambio sistemático de macro-F1 con orden aleatorio",
        "delta_macro_f1", mask_weights(order_random)
      ),
      hypothesis_row(
        "H6_inverse_vs_random_delta_f1",
        "Diferencia de cambio de macro-F1: orden inverso - aleatorio",
        "delta_macro_f1",
        weights_plus_minus(n_conditions, order_inverse, order_random)
      ),
      hypothesis_row(
        "H6_order_inverse_stability",
        "Estabilidad descriptiva con orden inverso",
        "stability", mask_weights(order_inverse), null = NULL
      ),
      hypothesis_row(
        "H6_order_random_stability",
        "Estabilidad descriptiva con orden aleatorio",
        "stability", mask_weights(order_random), null = NULL
      ),
      hypothesis_row(
        "H6_inverse_vs_random_stability",
        "Diferencia de estabilidad: orden inverso - aleatorio",
        "stability",
        weights_plus_minus(n_conditions, order_inverse, order_random)
      ),
      hypothesis_row(
        "H7_quantity_50_delta_f1",
        "Cambio de macro-F1 con 50% de evidencia",
        "delta_macro_f1", mask_weights(quantity_50)
      ),
      hypothesis_row(
        "H7_quantity_25_delta_f1",
        "Cambio de macro-F1 con 25% de evidencia",
        "delta_macro_f1", mask_weights(quantity_25)
      ),
      hypothesis_row(
        "H7_quantity_25_vs_50_delta_f1",
        "Diferencia de cambio de macro-F1: 25% - 50%",
        "delta_macro_f1",
        weights_plus_minus(n_conditions, quantity_25, quantity_50)
      ),
      hypothesis_row(
        "H7_quantity_50_delta_entropy",
        "Cambio de entropía con 50% de evidencia",
        "delta_entropy", mask_weights(quantity_50)
      ),
      hypothesis_row(
        "H7_quantity_25_delta_entropy",
        "Cambio de entropía con 25% de evidencia",
        "delta_entropy", mask_weights(quantity_25)
      ),
      hypothesis_row(
        "H7_quantity_25_vs_50_delta_entropy",
        "Diferencia de cambio de entropía: 25% - 50%",
        "delta_entropy",
        weights_plus_minus(n_conditions, quantity_25, quantity_50)
      )
    )

    elapsed <- as.numeric(difftime(Sys.time(), pass_started, units = "secs"))

    manifest <- list(
      schema_version = "v1",
      run_id = analysis_validation$run_id,
      baseline_run = full_run$validation$run_id,
      generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
      B = B,
      seed = robustness_seed,
      unit = "cluster",
      chunk_size = chunk_size,
      n_units = n_units,
      n_conditions = n_conditions,
      n_pairs = nrow(pass_data),
      n_claims = dplyr::n_distinct(pass_data$claim_id),
      n_clusters = n_units,
      min_nqa = min_nqa,
      metrics = metric_names,
      elapsed_seconds = elapsed,
      elapsed_draws_seconds = elapsed_draws
    )

    list(
      condition_metrics = condition_metrics,
      pairwise = pairwise,
      transition_by_model = transition_by_model,
      transition_overall = transition_overall,
      hypotheses = robustness_hypotheses,
      condition_info = condition_info,
      observed = observed,
      draws = boot_draws,
      manifest = manifest
    )
  }

  tagged_file <- function(file, suffix) {
    sub("\\.csv$", paste0(suffix, ".csv"), file)
  }

  write_pass_outputs <- function(pass, suffix = "", include_details = TRUE) {
    readr::write_csv(
      pass$condition_metrics,
      out_path(
        tagged_file("05_robustness_condition_metrics.csv", suffix),
        subdir = "tables"
      ),
      na = ""
    )
    readr::write_csv(
      pass$hypotheses,
      out_path(
        tagged_file("05_robustness_hypotheses.csv", suffix),
        subdir = "tables"
      ),
      na = ""
    )

    if (!include_details) {
      return(invisible(NULL))
    }

    readr::write_csv(
      pass$pairwise,
      out_path(tagged_file("05_robustness_pairwise.csv", suffix), subdir = "tables"),
      na = ""
    )
    readr::write_csv(
      pass$transition_by_model,
      out_path(tagged_file("05_transition_by_model.csv", suffix), subdir = "tables"),
      na = ""
    )
    readr::write_csv(
      pass$transition_overall,
      out_path(tagged_file("05_transition_overall.csv", suffix), subdir = "tables"),
      na = ""
    )
  }

  ## Muestra completa ----------------------------------------------------
  base_pass <- run_bootstrap_pass(merged, min_nqa = 0L)
  write_pass_outputs(base_pass, suffix = "", include_details = TRUE)

  jsonlite::write_json(
    base_pass$manifest,
    out_path("05_robustness_manifest.json", subdir = "logs"),
    pretty = TRUE,
    auto_unbox = TRUE
  )

  saveRDS(
    list(
      manifest = base_pass$manifest,
      condition_info = base_pass$condition_info,
      observed = base_pass$observed,
      draws = base_pass$draws
    ),
    out_path("05_robustness_draws.rds", subdir = "cache")
  )

  ## Sensibilidad por n_qa ------------------------------------------------
  sensitivity_specs <- list(
    list(min_nqa = 2L, subset = "n_qa>=2", suffix = "_nqa2"),
    list(min_nqa = 3L, subset = "n_qa>=3", suffix = "_nqa3"),
    list(min_nqa = 4L, subset = "n_qa>=4", suffix = "_nqa4")
  )

  sensitivity_passes <- lapply(
    sensitivity_specs,
    function(spec) {
      pass <- run_bootstrap_pass(merged, min_nqa = spec$min_nqa)
      write_pass_outputs(
        pass,
        suffix = spec$suffix,
        include_details = identical(spec$min_nqa, 3L)
      )
      list(spec = spec, pass = pass)
    }
  )

  nqa_sensitivity <- dplyr::bind_rows(
    base_pass$hypotheses |>
      dplyr::mutate(
        subset = "all",
        min_nqa = 0L,
        n_claims = base_pass$manifest$n_claims,
        n_clusters = base_pass$manifest$n_clusters,
        n_pairs = base_pass$manifest$n_pairs
      ),
    purrr::map_dfr(sensitivity_passes, function(entry) {
      entry$pass$hypotheses |>
        dplyr::mutate(
          subset = entry$spec$subset,
          min_nqa = entry$spec$min_nqa,
          n_claims = entry$pass$manifest$n_claims,
          n_clusters = entry$pass$manifest$n_clusters,
          n_pairs = entry$pass$manifest$n_pairs
        )
    })
  ) |>
    dplyr::select(
      subset, min_nqa, n_claims, n_clusters, n_pairs,
      hypothesis, description, metric, estimate, ci_low, ci_high,
      p_value, n_draws
    ) |>
    dplyr::arrange(hypothesis, min_nqa)

  readr::write_csv(
    nqa_sensitivity,
    out_path("05_robustness_nqa_sensitivity.csv", subdir = "tables"),
    na = ""
  )

  jsonlite::write_json(
    list(
      schema_version = "v1",
      run_id = analysis_validation$run_id,
      generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
      B = B,
      seed = robustness_seed,
      unit = "cluster",
      subsets = purrr::map_dfr(sensitivity_specs, function(spec) {
        entry <- sensitivity_passes[[which(vapply(
          sensitivity_specs,
          function(x) identical(x$min_nqa, spec$min_nqa),
          logical(1)
        ))]]
        tibble::tibble(
          subset = spec$subset,
          min_nqa = spec$min_nqa,
          n_claims = entry$pass$manifest$n_claims,
          n_clusters = entry$pass$manifest$n_clusters,
          n_pairs = entry$pass$manifest$n_pairs
        )
      })
    ),
    out_path("05_robustness_sensitivity_manifest.json", subdir = "logs"),
    pretty = TRUE,
    auto_unbox = TRUE
  )

  message(sprintf(
    "Robustez: B=%d, unidades=%d, condiciones=%d; sensibilidad n_qa=%s.",
    B,
    base_pass$manifest$n_units,
    base_pass$manifest$n_conditions,
    paste(
      vapply(sensitivity_passes, function(x) x$spec$subset, character(1)),
      collapse = ", "
    )
  ))
}
