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

hypothesis_decision <- function(hypothesis, estimate, ci_low, ci_high,
                                p_value = NA_real_,
                                p_adjusted = NA_real_,
                                p_tost = NA_real_,
                                equivalence_margin = NA_real_,
                                alpha = 0.05) {
  if (hypothesis %in% c(
    "H6_order_inverse_stability",
    "H6_order_random_stability"
  )) {
    return("descriptivo (nivel de estabilidad)")
  }

  if (!is.na(p_tost) && !is.na(equivalence_margin)) {
    if (p_tost < alpha) {
      return("equivalencia soportada")
    }
    if ((!is.na(ci_low) && ci_low > equivalence_margin) ||
      (!is.na(ci_high) && ci_high < -equivalence_margin)) {
      return("no equivalencia")
    }
    return("indeterminado")
  }

  p <- if (!is.na(p_adjusted)) p_adjusted else p_value

  if (is.na(p) || p >= alpha) {
    return("sin evidencia clara")
  }
  if (!is.na(ci_low) && ci_low > 0) {
    return("diferencia positiva")
  }
  if (!is.na(ci_high) && ci_high < 0) {
    return("diferencia negativa")
  }

  "sin evidencia clara"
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

build_bootstrap_tost_sensitivity <- function(rds) {
  condition_info <- rds$condition_info
  observed <- rds$observed[, "macro_f1"]
  draws <- rds$draws$macro_f1
  plus <- condition_info$evidence_condition == "E1"
  minus <- condition_info$evidence_condition == "E4"

  purrr::map_dfr(c(0.03, 0.05, 0.075, 0.10, 0.125), function(margin) {
    ct <- contrast_draws_masks(
      draws = draws,
      observed = observed,
      plus = plus,
      minus = minus,
      equivalence_margin = margin
    )

    tibble::tibble(
      source = "bootstrap pareado",
      margin = margin,
      estimate = ct$estimate,
      std_error = ct$boot_se,
      ci_low = ct$ci_low,
      ci_high = ct$ci_high,
      p_tost = ct$p_tost,
      equivalent = ct$p_tost < 0.05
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

calibration_by_class <- read_out_table("02_calibration_by_class.csv")
if (!is.null(calibration_by_class)) {
  readr::write_csv(
    calibration_by_class,
    out_path("07_calibration_by_class.csv", subdir = "tables"),
    na = ""
  )
}

calibration_by_correctness <- read_out_table("02_calibration_by_correctness.csv")
if (!is.null(calibration_by_correctness)) {
  readr::write_csv(
    calibration_by_correctness,
    out_path("07_calibration_by_correctness.csv", subdir = "tables"),
    na = ""
  )
}

calibration_by_condition <- read_out_table("02_calibration_by_condition.csv")
if (!is.null(calibration_by_condition)) {
  readr::write_csv(
    calibration_by_condition,
    out_path("07_calibration_by_condition.csv", subdir = "tables"),
    na = ""
  )
}

calibration_ts <- read_out_table("08_calibration_dev_by_model.csv")
calibration_ts_summary <- read_out_table("08_calibration_summary.csv")

mixed_global_tests <- NULL
mixed_random_effects <- NULL
mixed_diagnostics <- NULL
if (identical(run_id, "full")) {
  mixed_global_tests <- read_out_table("04_mixed_model_global_tests.csv")
  mixed_random_effects <- read_out_table("04_mixed_model_random_effects.csv")
  mixed_diagnostics <- read_out_table("04_mixed_model_diagnostics.csv")
}

if (!is.null(mixed_global_tests)) {
  readr::write_csv(
    mixed_global_tests,
    out_path("07_mixed_model_global_tests.csv", subdir = "tables"),
    na = ""
  )
}
if (!is.null(mixed_random_effects)) {
  readr::write_csv(
    mixed_random_effects,
    out_path("07_mixed_model_random_effects.csv", subdir = "tables"),
    na = ""
  )
}
if (!is.null(mixed_diagnostics)) {
  readr::write_csv(
    mixed_diagnostics,
    out_path("07_mixed_model_diagnostics.csv", subdir = "tables"),
    na = ""
  )
}

robustness_nqa <- read_out_table(
  "05_robustness_nqa_sensitivity.csv",
  run = "robustness"
)
if (!is.null(robustness_nqa)) {
  readr::write_csv(
    robustness_nqa,
    out_path("07_robustness_nqa_sensitivity.csv", subdir = "tables"),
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

## Sensibilidad del margen TOST ------------------------------------------

tost_sensitivity <- NULL
if (!is.null(full_bootstrap)) {
  tost_sensitivity <- build_bootstrap_tost_sensitivity(full_bootstrap)
}

mixed_tost <- NULL
if (identical(run_id, "full")) {
  mixed_tost <- read_out_table("04_mixed_model_tost_sensitivity.csv")
}
if (!is.null(mixed_tost)) {
  tost_sensitivity <- dplyr::bind_rows(tost_sensitivity, mixed_tost)
}
if (!is.null(tost_sensitivity) && nrow(tost_sensitivity) > 0L) {
  readr::write_csv(
    tost_sensitivity,
    out_path("07_tost_sensitivity.csv", subdir = "tables"),
    na = ""
  )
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
  primary_metric <- c(
    H1 = "macro_f1",
    H2 = "macro_f1",
    H3 = "macro_f1",
    H4 = "macro_f1",
    H5 = "prob_diff",
    H8 = "macro_f1",
    H9 = "prob_diff",
    H10 = "macro_f1"
  )
  primary_method <- c(
    H1 = "bootstrap pareado",
    H2 = "bootstrap pareado",
    H3 = "bootstrap pareado",
    H4 = "bootstrap pareado",
    H5 = "modelo mixto",
    H8 = "bootstrap pareado",
    H9 = "modelo mixto",
    H10 = "bootstrap pareado"
  )

  hypotheses <- hypotheses |>
    dplyr::mutate(
      block = sub("_.*$", "", hypothesis),
      adjust_family = paste(block, metric, method, sep = "|"),
      is_primary = (
        block %in% names(primary_metric) &
          metric == unname(primary_metric[block]) &
          method == unname(primary_method[block])
      ) | (
        block == "H8" &
          metric == "prob_diff" &
          method == "modelo mixto"
      )
    ) |>
    dplyr::group_by(adjust_family) |>
    dplyr::mutate(
      n_family = dplyr::n(),
      n_family_tested = sum(!is.na(p_value)),
      p_adjusted_holm = stats::p.adjust(p_value, method = "holm"),
      p_adjusted_bh = stats::p.adjust(p_value, method = "BH")
    ) |>
    dplyr::ungroup() |>
    dplyr::mutate(
      p_adjusted = dplyr::if_else(
        block %in% c("H6", "H7"),
        p_adjusted_bh,
        p_adjusted_holm
      ),
      in_confirmatory = is_primary & block != "H3"
    )

  confirmatory_index <- which(hypotheses$in_confirmatory)
  hypotheses$p_adjusted_confirmatory <- NA_real_
  if (length(confirmatory_index) > 0L) {
    hypotheses$p_adjusted_confirmatory[confirmatory_index] <- stats::p.adjust(
      hypotheses$p_value[confirmatory_index],
      method = "holm"
    )
  }

  global_tests <- NULL
  if (identical(run_id, "full")) {
    global_tests <- read_out_table("04_mixed_model_global_tests.csv")
  }
  if (!is.null(global_tests) && nrow(global_tests) > 0L) {
    global_map <- global_tests |>
      dplyr::group_by(block) |>
      dplyr::summarise(
        family_global_p = min(p_value, na.rm = TRUE),
        .groups = "drop"
      )
    hypotheses <- dplyr::left_join(hypotheses, global_map, by = "block")
  } else {
    hypotheses$family_global_p <- NA_real_
  }

  hypotheses <- hypotheses |>
    dplyr::mutate(
      decision_raw = mapply(
        hypothesis_decision,
        hypothesis, estimate, ci_low, ci_high,
        p_value = p_value,
        p_adjusted = NA_real_,
        p_tost = p_tost,
        equivalence_margin = equivalence_margin,
        SIMPLIFY = TRUE,
        USE.NAMES = FALSE
      ),
      decision = mapply(
        hypothesis_decision,
        hypothesis, estimate, ci_low, ci_high,
        p_value = p_value,
        p_adjusted = p_adjusted,
        p_tost = p_tost,
        equivalence_margin = equivalence_margin,
        SIMPLIFY = TRUE,
        USE.NAMES = FALSE
      ),
      bootstrap_b = as.integer(Sys.getenv(
        "TFM_ROBUSTNESS_B",
        unset = Sys.getenv("TFM_BOOTSTRAP_B", unset = "5000")
      )),
      p_resolution_limit = 2 / (bootstrap_b + 1),
      at_resolution_limit = !is.na(p_value) &
        grepl("bootstrap", method) &
        p_value <= p_resolution_limit + 1e-12
    ) |>
    dplyr::arrange(block, hypothesis, method)

  readr::write_csv(
    hypotheses,
    out_path("07_hypotheses.csv", subdir = "tables"),
    na = ""
  )

  hypotheses_summary <- hypotheses |>
    dplyr::filter(is_primary | block %in% c("H6", "H7")) |>
    dplyr::arrange(block) |>
    dplyr::select(
      block, hypothesis, description, metric, method,
      estimate, ci_low, ci_high,
      p_value, p_adjusted, p_adjusted_confirmatory,
      family_global_p, at_resolution_limit, decision
    )

  readr::write_csv(
    hypotheses_summary,
    out_path("07_hypotheses_summary.csv", subdir = "tables"),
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
  p_columns <- grep(
    "^(p_|family_global_p)", names(data), value = TRUE
  )
  for (column in p_columns) {
    values <- data[[column]]
    formatted <- ifelse(
      is.na(values),
      "",
      ifelse(
        values < 1e-3,
        formatC(values, format = "e", digits = 2),
        formatC(values, format = "f", digits = 3)
      )
    )
    data[[column]] <- formatted
  }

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
      block, hypothesis, description, method, estimate, ci_low, ci_high,
      p_value, p_adjusted, p_adjusted_confirmatory, p_tost, decision
    )

  report <- c(
    report,
    "## Contraste de hipótesis",
    "",
    paste(
      "Multiplicidad: Holm dentro de cada familia",
      "`bloque x métrica x método`; H6/H7 se ajustan con Benjamini-Hochberg",
      "por su carácter exploratorio. La columna",
      "`p_adjusted_confirmatory` aplica un Holm global a los contrastes",
      "primarios confirmatorios (H1, H2, H4, H5, H8, H9 y H10).",
      "H3 se excluye del ajuste Holm y se decide por equivalencia (TOST)."
    ),
    "",
    paste(
      "Los p-valores bootstrap están limitados por la resolución",
      "`2 / (B + 1)`; con B = 5000 el mínimo es 0.0004."
    ),
    "",
    md_table(hypothesis_table, caption = "Contrastes e intervalos"),
    ""
  )
  
  if (!is.null(hypotheses_summary) && nrow(hypotheses_summary) > 0) {
    report <- c(
      report,
      "### Resumen de contrastes primarios",
      "",
      md_table(
        hypotheses_summary,
        caption = "Contraste primario por bloque y decisión ajustada"
      ),
      ""
    )
  }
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

if (!is.null(calibration_by_correctness)) {
  report <- c(
    report,
    "### Calibración por corrección",
    "",
    md_table(
      calibration_by_correctness,
      caption = "Confianza y calibración en aciertos y errores"
    ),
    ""
  )
}

if (!is.null(calibration_by_class)) {
  report <- c(
    report,
    "### Calibración por clase",
    "",
    md_table(
      calibration_by_class,
      caption = "Calibración específica por clase verdadera"
    ),
    ""
  )
}

if (!is.null(calibration_ts) && identical(run_id, "full")) {
  ts_cols <- intersect(
    c(
      "model_id", "T", "boundary_solution", "n_dev",
      "nll_raw", "nll_cal", "delta_nll",
      "brier_raw", "brier_cal", "ece_raw", "ece_cal",
      "accuracy_raw", "accuracy_cal",
      "macro_f1_raw", "macro_f1_cal", "argmax_changes"
    ),
    names(calibration_ts)
  )

  report <- c(
    report,
    "## Temperature scaling (calib -> dev)",
    "",
    paste(
      "Un T por modelo ajustado en `calib` con las 10 condiciones",
      "(5 evidencias x 2 adaptaciones) y aplicado sin reajuste en `dev`.",
      "Los valores T = 1000 de `granite_2b` y `qwen_2b` están en el",
      "límite superior del optimizador (`boundary_solution = TRUE`):",
      "indican saturación hacia probabilidad uniforme, no un óptimo",
      "finito. El escalado no cambia `argmax` ni las métricas de",
      "clasificación."
    ),
    "",
    md_table(
      calibration_ts[ts_cols],
      caption = "Calibración temperature scaling por modelo en dev"
    ),
    ""
  )

  if (!is.null(calibration_ts_summary)) {
    summary_cols <- intersect(
      c(
        "scope", "model_id", "n_conditions", "n_nll_improved",
        "share_nll_improved", "mean_delta_nll", "worst_delta_nll",
        "mean_delta_ece", "worst_delta_ece"
      ),
      names(calibration_ts_summary)
    )
    report <- c(
      report,
      md_table(
        calibration_ts_summary[summary_cols],
        caption = "Resumen de condiciones mejoradas por temperature scaling"
      ),
      ""
    )
  }
}

if (!is.null(mixed_global_tests)) {
  report <- c(
    report,
    "## Tests globales del modelo mixto",
    "",
    md_table(
      mixed_global_tests,
      caption = "Tests ómnibus de las familias de hipótesis"
    ),
    ""
  )
}

if (!is.null(mixed_random_effects)) {
  report <- c(
    report,
    "## Estructura de efectos aleatorios",
    "",
    md_table(
      mixed_random_effects,
      caption = "Comparación de modelos con distintos efectos aleatorios"
    ),
    ""
  )
}

if (!is.null(mixed_diagnostics)) {
  report <- c(
    report,
    "## Diagnósticos del modelo mixto",
    "",
    md_table(mixed_diagnostics, caption = "Diagnósticos del modelo primario"),
    ""
  )
}

if (!is.null(tost_sensitivity)) {
  report <- c(
    report,
    "## Sensibilidad del margen TOST",
    "",
    md_table(
      tost_sensitivity,
      caption = "Equivalencia de H3 para distintos márgenes"
    ),
    ""
  )
}

if (!is.null(robustness_nqa)) {
  report <- c(
    report,
    "## Sensibilidad de robustez por n_qa",
    "",
    md_table(
      robustness_nqa,
      caption = "H6/H7 restringido a claims con suficiente evidencia"
    ),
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
  hypotheses_summary = if (exists("hypotheses_summary")) {
    hypotheses_summary
  } else {
    NULL
  },
  calibration = calibration,
  calibration_by_class = calibration_by_class,
  calibration_by_correctness = calibration_by_correctness,
  calibration_by_condition = calibration_by_condition,
  mixed_fit = mixed_fit,
  mixed_coefficients = mixed_coefficients,
  mixed_global_tests = mixed_global_tests,
  mixed_random_effects = mixed_random_effects,
  mixed_diagnostics = mixed_diagnostics,
  tost_sensitivity = tost_sensitivity,
  robustness_overview = robustness_overview,
  robustness_summary = robustness_summary,
  robustness_nqa = robustness_nqa
)

saveRDS(
  bundle,
  out_path("07_analysis_bundle.rds", subdir = "cache")
)

message(sprintf(
  "Tablas finales e informe escritos en %s.",
  out_path(subdir = "tables")
))
