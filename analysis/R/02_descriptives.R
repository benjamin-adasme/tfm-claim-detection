# analysis/R/02_descriptives.R
# Responsabilidad: descriptivas del run activo (tablas, sin inferencia).

current_run_id <- analysis_validation$run_id

condition_vars <- c(
  "condition_key",
  "model_id",
  "family",
  "size",
  "adaptation",
  "evidence_condition",
  "perturbation",
  "experiment_type"
)

## Resumen del run -------------------------------------------------------

run_summary <- summarise_performance(predictions) |>
  dplyr::transmute(
    run_id = current_run_id,
    n_predictions = n,
    n_claims = dplyr::n_distinct(predictions$claim_id),
    n_clusters = dplyr::n_distinct(predictions$cluster_id),
    n_models = dplyr::n_distinct(predictions$model_id),
    n_conditions = dplyr::n_distinct(predictions$condition_key),
    n_experiment_types = dplyr::n_distinct(predictions$experiment_type),
    accuracy,
    balanced_accuracy,
    macro_f1,
    brier_score,
    log_loss,
    mean_confidence,
    mean_entropy,
    n_prob_complete = n_prob,
    n_evaluable = sum(predictions$evaluable, na.rm = TRUE),
    share_evaluable = mean(predictions$evaluable, na.rm = TRUE),
    n_valid_output = sum(predictions$valid_output, na.rm = TRUE),
    share_valid_output = mean(predictions$valid_output, na.rm = TRUE),
    n_parse_valid = sum(predictions$parse_valid, na.rm = TRUE),
    share_parse_valid = mean(predictions$parse_valid, na.rm = TRUE),
    n_errors = sum(!is.na(predictions$error_type) & predictions$error_type != ""),
    mean_input_tokens = mean(predictions$input_tokens, na.rm = TRUE),
    median_input_tokens = stats::median(predictions$input_tokens, na.rm = TRUE),
    mean_output_tokens = mean(predictions$output_tokens, na.rm = TRUE),
    median_output_tokens = stats::median(predictions$output_tokens, na.rm = TRUE),
    mean_latency = mean(predictions$latency, na.rm = TRUE),
    median_latency = stats::median(predictions$latency, na.rm = TRUE)
  )

## Claims y clusters -----------------------------------------------------

claims_label_distribution <- claims |>
  dplyr::count(split, y_true_code, label, name = "n") |>
  dplyr::group_by(split) |>
  dplyr::mutate(pct = n / sum(n)) |>
  dplyr::ungroup() |>
  dplyr::arrange(split, y_true_code)

cluster_summary <- tibble::tibble(
  n_clusters = nrow(clusters),
  n_claims = nrow(claims),
  n_singleton_clusters = sum(clusters$n_claims == 1),
  n_multi_claim_clusters = sum(clusters$n_claims > 1),
  n_claims_in_multi_clusters = sum(clusters$n_claims[clusters$n_claims > 1]),
  pct_claims_in_multi_clusters = n_claims_in_multi_clusters / n_claims,
  mean_cluster_size = mean(clusters$n_claims),
  median_cluster_size = stats::median(clusters$n_claims),
  max_cluster_size = max(clusters$n_claims)
)

cluster_size_distribution <- clusters |>
  dplyr::count(n_claims, name = "n_clusters") |>
  dplyr::mutate(pct_clusters = n_clusters / sum(n_clusters)) |>
  dplyr::arrange(n_claims)

## Rendimiento -----------------------------------------------------------

performance_by_model <- summarise_performance(
  predictions,
  model_id, family, size
) |>
  dplyr::arrange(model_id)

performance_by_condition <- summarise_performance(
  predictions,
  dplyr::across(dplyr::all_of(condition_vars))
) |>
  dplyr::arrange(model_id, evidence_condition, adaptation, perturbation)

## Métricas por clase ----------------------------------------------------

class_metrics_by_model <- predictions |>
  dplyr::group_by(model_id, family, size) |>
  dplyr::group_modify(~ per_class_metrics(.x$y_true_code, .x$y_pred_code)) |>
  dplyr::ungroup() |>
  dplyr::group_by(model_id) |>
  dplyr::mutate(
    support_pct = support / sum(support),
    predicted_pct = predicted_n / sum(predicted_n)
  ) |>
  dplyr::ungroup() |>
  dplyr::arrange(model_id, label_code)

class_metrics_by_condition <- predictions |>
  dplyr::group_by(dplyr::across(dplyr::all_of(condition_vars))) |>
  dplyr::group_modify(~ per_class_metrics(.x$y_true_code, .x$y_pred_code)) |>
  dplyr::ungroup() |>
  dplyr::group_by(condition_key) |>
  dplyr::mutate(
    support_pct = support / sum(support),
    predicted_pct = predicted_n / sum(predicted_n)
  ) |>
  dplyr::ungroup() |>
  dplyr::arrange(
    model_id, evidence_condition, adaptation, perturbation, label_code
  )

## Matriz de confusión ---------------------------------------------------

confusion_by_model <- predictions |>
  dplyr::group_by(model_id, family, size) |>
  dplyr::group_modify(~ confusion_counts(.x$y_true_code, .x$y_pred_code)) |>
  dplyr::ungroup() |>
  dplyr::arrange(model_id, truth, predicted)

## Calibración e incertidumbre -------------------------------------------

calibration_by_model <- predictions |>
  dplyr::group_by(model_id, family, size) |>
  dplyr::group_modify(~ calibration_metrics(.x$y_true_code, prob_matrix(.x))) |>
  dplyr::ungroup() |>
  dplyr::arrange(model_id)

calibration_bins_by_model <- predictions |>
  dplyr::group_by(model_id) |>
  dplyr::group_modify(~ calibration_bins(.x$y_true_code, prob_matrix(.x))) |>
  dplyr::ungroup() |>
  dplyr::mutate(model_id = as.character(model_id))

calibration_bins_overall <- calibration_bins(
  predictions$y_true_code,
  prob_matrix(predictions)
) |>
  dplyr::mutate(model_id = "all", .before = 1)

calibration_bins_table <- dplyr::bind_rows(
  calibration_bins_by_model,
  calibration_bins_overall
) |>
  dplyr::arrange(model_id, bin)

calibration_by_class <- predictions |>
  dplyr::group_by(model_id) |>
  dplyr::group_modify(~ calibration_classwise(.x$y_true_code, prob_matrix(.x))) |>
  dplyr::ungroup() |>
  dplyr::arrange(model_id, label_code)

calibration_by_correctness <- predictions |>
  dplyr::group_by(model_id) |>
  dplyr::group_modify(~ calibration_correctness(.x$y_true_code, prob_matrix(.x))) |>
  dplyr::ungroup() |>
  dplyr::arrange(model_id, dplyr::desc(correct))

calibration_by_condition <- predictions |>
  dplyr::group_by(evidence_condition, perturbation) |>
  dplyr::group_modify(
    ~ calibration_summary_rows(
      calibration_row_data(.x$y_true_code, prob_matrix(.x))
    )
  ) |>
  dplyr::ungroup() |>
  dplyr::arrange(evidence_condition, perturbation)

## Operaciones y calidad -------------------------------------------------

operations_by_model <- predictions |>
  dplyr::group_by(model_id, family, size) |>
  dplyr::summarise(
    n = dplyr::n(),
    n_evaluable = sum(evaluable, na.rm = TRUE),
    share_evaluable = mean(evaluable, na.rm = TRUE),
    n_valid_output = sum(valid_output, na.rm = TRUE),
    share_valid_output = mean(valid_output, na.rm = TRUE),
    n_parse_valid = sum(parse_valid, na.rm = TRUE),
    share_parse_valid = mean(parse_valid, na.rm = TRUE),
    n_errors = sum(!is.na(error_type) & error_type != ""),
    n_prob_complete = sum(stats::complete.cases(p_a, p_b, p_c, p_d)),
    mean_predicted_confidence = mean(predicted_confidence, na.rm = TRUE),
    mean_input_tokens = mean(input_tokens, na.rm = TRUE),
    median_input_tokens = stats::median(input_tokens, na.rm = TRUE),
    mean_output_tokens = mean(output_tokens, na.rm = TRUE),
    median_output_tokens = stats::median(output_tokens, na.rm = TRUE),
    mean_latency = mean(latency, na.rm = TRUE),
    median_latency = stats::median(latency, na.rm = TRUE),
    max_latency = max(latency, na.rm = TRUE),
    .groups = "drop"
  ) |>
  dplyr::arrange(model_id)

## Escritura -------------------------------------------------------------

descriptive_tables <- list(
  "02_run_summary.csv" = run_summary,
  "02_claims_label_distribution.csv" = claims_label_distribution,
  "02_cluster_summary.csv" = cluster_summary,
  "02_cluster_size_distribution.csv" = cluster_size_distribution,
  "02_performance_by_model.csv" = performance_by_model,
  "02_performance_by_condition.csv" = performance_by_condition,
  "02_class_metrics_by_model.csv" = class_metrics_by_model,
  "02_class_metrics_by_condition.csv" = class_metrics_by_condition,
  "02_confusion_by_model.csv" = confusion_by_model,
  "02_calibration_by_model.csv" = calibration_by_model,
  "02_calibration_bins.csv" = calibration_bins_table,
  "02_calibration_by_class.csv" = calibration_by_class,
  "02_calibration_by_correctness.csv" = calibration_by_correctness,
  "02_calibration_by_condition.csv" = calibration_by_condition,
  "02_operations_by_model.csv" = operations_by_model
)

purrr::iwalk(
  descriptive_tables,
  ~ readr::write_csv(.x, out_path(.y, subdir = "tables"), na = "")
)

message(sprintf(
  "Descriptivas escritas en %s (%d tablas).",
  out_path(subdir = "tables"),
  length(descriptive_tables)
))
