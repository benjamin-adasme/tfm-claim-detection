# analysis/R/07_tables.R
# Tablas finales, contraste de hipótesis y mini-informe en Markdown.

read_out_table <- function(file, subdir = "tables", run = run_id) {
  path <- out_path(file, subdir = subdir, run = run)
  if (!fs::file_exists(path)) {
    message("Tabla omitida: no existe ", path)
    return(NULL)
  }
  readr::read_csv(path, show_col_types = FALSE, progress = FALSE)
}

hypothesis_descriptions <- c(
  "H1_E1_minus_E2" = "E1 (gold con respuestas) - E2 (gold sin respuestas)",
  "H2_E1_minus_E3" = "E1 (gold) - E3 (evidencia irrelevante)",
  "H3_E1_minus_E4" = "E1 (gold) - E4 (gold + irrelevante); equivalencia",
  "H4_few_minus_zero_at_E1" = "Few-shot - zero-shot en E1",
  "H8_large_minus_small_at_E1" = "Escala grande - pequeña en E1",
  "H10_scale_by_evidence_did" = "Diferencia de diferencias: (E1-E0) grande - pequeña",
  "H5_small_ibm_minus_mistral_at_E1" = "IBM - Mistral (tamaño pequeño, E1)",
  "H5_small_ibm_minus_qwen_at_E1" = "IBM - Qwen (tamaño pequeño, E1)",
  "H5_small_mistral_minus_qwen_at_E1" = "Mistral - Qwen (tamaño pequeño, E1)",
  "H5_large_ibm_minus_mistral_at_E1" = "IBM - Mistral (tamaño grande, E1)",
  "H5_large_ibm_minus_qwen_at_E1" = "IBM - Qwen (tamaño grande, E1)",
  "H5_large_mistral_minus_qwen_at_E1" = "Mistral - Qwen (tamaño grande, E1)",
  "H9_ibm_minus_mistral_scale_effect_at_E1" = "Efecto de escala IBM - Mistral en E1",
  "H9_ibm_minus_qwen_scale_effect_at_E1" = "Efecto de escala IBM - Qwen en E1",
  "H9_mistral_minus_qwen_scale_effect_at_E1" = "Efecto de escala Mistral - Qwen en E1",
  "H8_ibm_large_minus_small_at_E1" = "Escala grande - pequeña en IBM (E1)",
  "H8_mistral_large_minus_small_at_E1" = "Escala grande - pequeña en Mistral (E1)",
  "H8_qwen_large_minus_small_at_E1" = "Escala grande - pequeña en Qwen (E1)"
)

hypothesis_decision <- function(hypothesis, estimate, ci_low, ci_high, p_tost,
                                alpha = 0.05) {
  dplyr::case_when(
    hypothesis %in% c(
      "H6_order_inverse_stability",
      "H6_order_random_stability"
    ) ~ "descriptivo (nivel de estabilidad)",
    !is.na(p_tost) & p_tost < alpha ~ "equivalencia soportada",
    !is.na(ci_low) & ci_low > 0 ~ "diferencia positiva",
    !is.na(ci_high) & ci_high < 0 ~ "diferencia negativa",
    TRUE ~ "sin evidencia clara"
  )
}

build_bootstrap_hypotheses <- function(rds) {
  condition_info <- rds$condition_info
  observed <- rds$observed
  draws <- rds$draws
  metric <- "macro_f1"

  make_row <- function(name, description, plus, minus,
                       equivalence_margin = NULL) {
    ct <- contrast_draws_masks(
      draws = draws[[metric]],
      observed = observed[, metric],
      plus = plus,
      minus = minus,
      equivalence_margin = equivalence_margin
    )

    tibble::tibble(
      hypothesis = name,
      description = description,
      metric = metric,
      estimate = ct$estimate,
      ci_low = ct$ci_low,
      ci_high = ct$ci_high,
      p_value = ct$p_value,
      p_tost = ct$p_tost,
      equivalence_margin = ct$equivalence_margin,
      method = "bootstrap pareado",
      n_draws = ct$n_draws
    )
  }

  specs <- list(
    list(
      "H1_E1_minus_E2",
      "Diferencia de macro-F1: E1 - E2",
      condition_info$evidence_condition == "E1",
      condition_info$evidence_condition == "E2",
      NULL
    ),
    list(
      "H2_E1_minus_E3",
      "Diferencia de macro-F1: E1 - E3",
      condition_info$evidence_condition == "E1",
      condition_info$evidence_condition == "E3",
      NULL
    ),
    list(
      "H3_E1_minus_E4",
      "Diferencia de macro-F1: E1 - E4 (TOST, margen 0.05)",
      condition_info$evidence_condition == "E1",
      condition_info$evidence_condition == "E4",
      0.05
    ),
    list(
      "H4_few_minus_zero_at_E1",
      "Diferencia de macro-F1: few-shot - zero-shot en E1",
      condition_info$evidence_condition == "E1" &
        condition_info$adaptation == "few_shot",
      condition_info$evidence_condition == "E1" &
        condition_info$adaptation == "zero_shot",
      NULL
    ),
    list(
      "H8_large_minus_small_at_E1",
      "Diferencia de macro-F1: escala grande - pequeña en E1",
      condition_info$evidence_condition == "E1" &
        condition_info$size == "large",
      condition_info$evidence_condition == "E1" &
        condition_info$size == "small",
      NULL
    ),
    list(
      "H10_scale_by_evidence_did",
      "Diferencia de diferencias: (E1-E0) grande - pequeña",
      (condition_info$evidence_condition == "E1" &
        condition_info$size == "large") |
        (condition_info$evidence_condition == "E0" &
          condition_info$size == "small"),
      (condition_info$evidence_condition == "E0" &
        condition_info$size == "large") |
        (condition_info$evidence_condition == "E1" &
          condition_info$size == "small"),
      NULL
    )
  )

  family_pairs <- utils::combn(c("ibm", "mistral", "qwen"), 2)

  for (size in c("small", "large")) {
    for (k in seq_len(ncol(family_pairs))) {
      fa <- family_pairs[1, k]
      fb <- family_pairs[2, k]
      specs[[length(specs) + 1L]] <- list(
        paste0("H5_", size, "_", fa, "_minus_", fb, "_at_E1"),
        paste0("Diferencia de macro-F1: ", fa, " - ", fb,
               " (tamaño ", size, ", E1)"),
        condition_info$evidence_condition == "E1" &
          condition_info$size == size &
          condition_info$family == fa,
        condition_info$evidence_condition == "E1" &
          condition_info$size == size &
          condition_info$family == fb,
        NULL
      )
    }
  }

  for (k in seq_len(ncol(family_pairs))) {
    fa <- family_pairs[1, k]
    fb <- family_pairs[2, k]
    specs[[length(specs) + 1L]] <- list(
      paste0("H9_", fa, "_minus_", fb, "_scale_effect_at_E1"),
      paste0("Diferencia del efecto de escala: ", fa, " - ", fb),
      (condition_info$evidence_condition == "E1" &
        condition_info$size == "large" &
        condition_info$family == fa) |
        (condition_info$evidence_condition == "E1" &
          condition_info$size == "small" &
          condition_info$family == fb),
      (condition_info$evidence_condition == "E1" &
        condition_info$size == "small" &
        condition_info$family == fa) |
        (condition_info$evidence_condition == "E1" &
          condition_info$size == "large" &
          condition_info$family == fb),
      NULL
    )
  }

  purrr::map_dfr(specs, function(x) {
    make_row(
      name = x[[1]],
      description = x[[2]],
      plus = x[[3]],
      minus = x[[4]],
      equivalence_margin = x[[5]]
    )
  })
}

## Tablas principales -----------------------------------------------------

macro_wide <- NULL
accuracy_wide <- NULL
bootstrap_macro <- NULL

performance_condition <- read_out_table("02_performance_by_condition.csv")

if (!is.null(performance_condition) && identical(run_id, "full")) {
  macro_wide <- performance_condition |>
    dplyr::select(
      model_id, family, size, adaptation, evidence_condition, macro_f1
    ) |>
    tidyr::pivot_wider(
      names_from = evidence_condition,
      values_from = macro_f1,
      names_prefix = "macro_f1_"
    ) |>
    dplyr::arrange(model_id, adaptation)

  accuracy_wide <- performance_condition |>
    dplyr::select(
      model_id, family, size, adaptation, evidence_condition, accuracy
    ) |>
    tidyr::pivot_wider(
      names_from = evidence_condition,
      values_from = accuracy,
      names_prefix = "accuracy_"
    ) |>
    dplyr::arrange(model_id, adaptation)

  readr::write_csv(
    macro_wide,
    out_path("07_main_macro_f1_wide.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    accuracy_wide,
    out_path("07_main_accuracy_wide.csv", subdir = "tables"),
    na = ""
  )
}

bootstrap_metrics <- read_out_table("03_bootstrap_condition_metrics.csv")
if (!is.null(bootstrap_metrics)) {
  bootstrap_macro <- bootstrap_metrics |>
    dplyr::filter(metric == "macro_f1") |>
    dplyr::select(
      condition_key, model_id, family, size, adaptation,
      evidence_condition, perturbation, experiment_type,
      observed, boot_mean, boot_se, ci_low, ci_high
    ) |>
    dplyr::arrange(model_id, adaptation, evidence_condition, perturbation)

  readr::write_csv(
    bootstrap_macro,
    out_path("07_bootstrap_macro_f1_ci.csv", subdir = "tables"),
    na = ""
  )
}

calibration <- read_out_table("02_calibration_by_model.csv")
if (!is.null(calibration)) {
  readr::write_csv(
    calibration,
    out_path("07_calibration_by_model.csv", subdir = "tables"),
    na = ""
  )
}

## Hipótesis --------------------------------------------------------------

full_bootstrap_path <- out_path(
  "03_bootstrap_draws_full.rds",
  subdir = "cache",
  run = "full"
)

full_bootstrap <- NULL
if (identical(run_id, "full") && fs::file_exists(full_bootstrap_path)) {
  full_bootstrap <- readRDS(full_bootstrap_path)
}

bootstrap_hypotheses <- NULL
if (!is.null(full_bootstrap)) {
  bootstrap_hypotheses <- build_bootstrap_hypotheses(full_bootstrap)
}

mixed_contrasts <- NULL
if (identical(run_id, "full")) {
  mixed_contrasts <- read_out_table("04_mixed_model_contrasts.csv")
}
mixed_hypotheses <- NULL
if (!is.null(mixed_contrasts)) {
  mixed_hypotheses <- mixed_contrasts |>
    dplyr::transmute(
      hypothesis,
      description = dplyr::coalesce(
        unname(hypothesis_descriptions[hypothesis]),
        hypothesis
      ),
      metric = "prob_diff",
      estimate,
      ci_low,
      ci_high,
      p_value,
      p_tost,
      equivalence_margin,
      method = "modelo mixto",
      n_draws = NA_integer_
    )
}

robustness_hypotheses <- read_out_table(
  "05_robustness_hypotheses.csv",
  run = "robustness"
)

if (!is.null(robustness_hypotheses)) {
  robustness_hypotheses <- robustness_hypotheses |>
    dplyr::mutate(
      p_tost = NA_real_,
      equivalence_margin = NA_real_,
      method = "bootstrap robustez"
    )
}

hypotheses <- dplyr::bind_rows(
  if (identical(run_id, "full")) bootstrap_hypotheses,
  if (identical(run_id, "full")) mixed_hypotheses,
  robustness_hypotheses
)

if (!is.null(hypotheses) && nrow(hypotheses) > 0) {
  hypotheses <- hypotheses |>
    dplyr::mutate(
      decision = hypothesis_decision(
        hypothesis, estimate, ci_low, ci_high, p_tost
      )
    ) |>
    dplyr::arrange(hypothesis, method)

  readr::write_csv(
    hypotheses,
    out_path("07_hypotheses.csv", subdir = "tables"),
    na = ""
  )
}

## Robustez ---------------------------------------------------------------

robustness_metrics <- read_out_table(
  "05_robustness_condition_metrics.csv",
  run = "robustness"
)

robustness_summary <- NULL
robustness_overview <- NULL

if (!is.null(robustness_metrics)) {
  keep_metrics <- c(
    "stability", "both_correct", "delta_macro_f1", "delta_accuracy",
    "delta_confidence", "delta_entropy"
  )

  robustness_summary <- robustness_metrics |>
    dplyr::filter(metric %in% keep_metrics) |>
    dplyr::select(
      condition_key, model_id, family, size, adaptation, perturbation,
      experiment_type, metric, observed, boot_mean, boot_se, ci_low, ci_high
    ) |>
    dplyr::arrange(model_id, adaptation, perturbation, metric)

  robustness_overview <- robustness_summary |>
    dplyr::group_by(perturbation, metric) |>
    dplyr::summarise(
      mean_estimate = mean(observed),
      mean_ci_low = mean(ci_low),
      mean_ci_high = mean(ci_high),
      .groups = "drop"
    ) |>
    dplyr::arrange(metric, perturbation)

  readr::write_csv(
    robustness_summary,
    out_path("07_robustness_summary.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    robustness_overview,
    out_path("07_robustness_overview.csv", subdir = "tables"),
    na = ""
  )
}

## Informe ---------------------------------------------------------------

run_summary <- read_out_table("02_run_summary.csv")
mixed_fit <- NULL
mixed_coefficients <- NULL
if (identical(run_id, "full")) {
  mixed_fit <- read_out_table("04_mixed_model_fit.csv")
  mixed_coefficients <- read_out_table("04_mixed_model_coefficients.csv")
}

md_table <- function(data, digits = 3, caption = NULL) {
  knitr::kable(
    data,
    format = "pipe",
    digits = digits,
    caption = caption,
    row.names = FALSE
  )
}

report <- c(
  "# Resultados del análisis",
  "",
  sprintf("- Run: `%s`", analysis_validation$run_id),
  sprintf("- Directorio: `%s`", run_id),
  sprintf(
    "- Generado: %s",
    format(Sys.time(), "%Y-%m-%d %H:%M:%S", tz = "UTC")
  ),
  sprintf("- Bootstrap: %s réplicas por cluster", Sys.getenv(
    "TFM_BOOTSTRAP_B", unset = "5000"
  )),
  ""
)

if (!is.null(run_summary)) {
  summary_cols <- intersect(
    c(
      "run_id", "n_predictions", "n_claims", "n_clusters", "n_models",
      "n_conditions", "accuracy", "balanced_accuracy", "macro_f1",
      "brier_score", "log_loss", "mean_confidence", "mean_entropy"
    ),
    names(run_summary)
  )

  report <- c(
    report,
    "## Resumen del run",
    "",
    md_table(run_summary[summary_cols], caption = "Resumen global"),
    ""
  )
}

if (!is.null(macro_wide) && nrow(macro_wide) > 0) {
  report <- c(
    report,
    "## Rendimiento principal",
    "",
    md_table(macro_wide, caption = "Macro-F1 por modelo, adaptación y evidencia"),
    ""
  )
}

if (!is.null(bootstrap_macro) && nrow(bootstrap_macro) > 0) {
  if (identical(run_id, "full")) {
    bootstrap_e1 <- bootstrap_macro |>
      dplyr::filter(evidence_condition == "E1") |>
      dplyr::select(
        model_id, adaptation, observed, ci_low, ci_high, boot_se
      )

    report <- c(
      report,
      "## Incertidumbre bootstrap en E1",
      "",
      md_table(
        bootstrap_e1,
        caption = "Macro-F1 en E1 con IC bootstrap al 95%"
      ),
      ""
    )
  } else {
    bootstrap_e1 <- bootstrap_macro |>
      dplyr::filter(evidence_condition == "E1") |>
      dplyr::select(
        model_id, adaptation, perturbation, observed, ci_low, ci_high, boot_se
      ) |>
      dplyr::arrange(model_id, adaptation, perturbation)

    report <- c(
      report,
      "## Incertidumbre bootstrap en E1 bajo perturbaciones",
      "",
      md_table(
        bootstrap_e1,
        caption = "Macro-F1 en E1 con IC bootstrap al 95%, por perturbación"
      ),
      ""
    )
  }
}

if (!is.null(hypotheses) && nrow(hypotheses) > 0) {
  hypothesis_table <- hypotheses |>
    dplyr::select(
      hypothesis, description, method, estimate, ci_low, ci_high,
      p_value, p_tost, decision
    )

  report <- c(
    report,
    "## Contraste de hipótesis",
    "",
    md_table(hypothesis_table, caption = "Contrastes e intervalos"),
    ""
  )
}

if (!is.null(mixed_fit)) {
  mixed_cols <- intersect(
    c(
      "n_observations", "n_clusters", "n_claims", "random_intercept_sd",
      "icc_adjusted", "converged", "singular", "formula"
    ),
    names(mixed_fit)
  )

  report <- c(
    report,
    "## Modelo mixto",
    "",
    md_table(mixed_fit[mixed_cols], caption = "Ajuste del modelo mixto"),
    ""
  )
}

if (!is.null(mixed_coefficients)) {
  top_coefficients <- mixed_coefficients |>
    dplyr::arrange(p_value) |>
    dplyr::slice_head(n = 12) |>
    dplyr::select(term, odds_ratio, conf_low, conf_high, p_value)

  report <- c(
    report,
    md_table(
      top_coefficients,
      caption = "Coeficientes con menor p-valor (odds ratios)"
    ),
    ""
  )
}

if (!is.null(calibration)) {
  report <- c(
    report,
    "## Calibración",
    "",
    md_table(calibration, caption = "Calibración por modelo"),
    ""
  )
}

if (!is.null(robustness_overview)) {
  report <- c(
    report,
    "## Robustez",
    "",
    md_table(
      robustness_overview,
      caption = "Resumen de robustez por perturbación"
    ),
    ""
  )
}

figure_files <- sort(fs::dir_ls(
  out_path(subdir = "figures"),
  glob = "*.png",
  fail = FALSE
))

if (length(figure_files) > 0) {
  report <- c(
    report,
    "## Figuras",
    "",
    paste0("- `", fs::path_file(figure_files), "`"),
    ""
  )
}

report_path <- out_path("07_report.md", subdir = "tables")
writeLines(report, report_path, useBytes = TRUE)

## Bundle reproducible ---------------------------------------------------

bundle <- list(
  run_id = analysis_validation$run_id,
  generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
  run_summary = run_summary,
  macro_wide = macro_wide,
  accuracy_wide = accuracy_wide,
  bootstrap_macro = bootstrap_macro,
  hypotheses = hypotheses,
  calibration = calibration,
  mixed_fit = mixed_fit,
  mixed_coefficients = mixed_coefficients,
  robustness_overview = robustness_overview,
  robustness_summary = robustness_summary
)

saveRDS(
  bundle,
  out_path("07_analysis_bundle.rds", subdir = "cache")
)

message(sprintf(
  "Tablas finales e informe escritos en %s.",
  out_path(subdir = "tables")
))
