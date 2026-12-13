# analysis/R/04_mixed_models.R
# Modelos mixtos logísticos para la probabilidad de acierto.
# Solo se ejecuta en el run principal (`full`).

if (!identical(run_id, "full")) {
  message("04_mixed_models.R: se omite (solo aplica al run principal).")
} else {
  suppressPackageStartupMessages({
    library(lme4)
    library(emmeans)
    library(broom.mixed)
    library(performance)
  })

  model_data <- predictions
  model_data$correct <- as.integer(model_data$is_correct)
  model_data$evidence_condition <- factor(
    model_data$evidence_condition,
    levels = c("E1", "E0", "E2", "E3", "E4")
  )
  model_data$adaptation <- factor(
    model_data$adaptation,
    levels = c("zero_shot", "few_shot")
  )
  model_data$family <- factor(
    model_data$family,
    levels = c("ibm", "mistral", "qwen")
  )
  model_data$size <- factor(
    model_data$size,
    levels = c("small", "large")
  )

  fit_control <- glmerControl(
    optimizer = "bobyqa",
    optCtrl = list(maxfun = 2e5)
  )

  fit_mixed <- function(formula) {
    glmer(
      formula,
      data = model_data,
      family = binomial,
      control = fit_control
    )
  }

  m0 <- fit_mixed(correct ~ 1 + (1 | cluster_id))
  m1 <- fit_mixed(
    correct ~ evidence_condition + adaptation + family + size + (1 | cluster_id)
  )
  m2 <- fit_mixed(
    correct ~ evidence_condition * adaptation +
      family * size +
      size * evidence_condition +
      size * adaptation +
      (1 | cluster_id)
  )

  model_labels <- c(
    m0 = "intercepto + (1 | cluster)",
    m1 = "efectos principales + (1 | cluster)",
    m2 = "interacciones hipotetizadas + (1 | cluster)"
  )

  lrt <- anova(m0, m1, m2)
  lrt$model <- rownames(lrt)
  rownames(lrt) <- NULL

  comparison <- tibble::tibble(
    model = names(model_labels),
    description = unname(model_labels),
    n_parameters = c(
      attr(stats::logLik(m0), "df"),
      attr(stats::logLik(m1), "df"),
      attr(stats::logLik(m2), "df")
    ),
    AIC = c(stats::AIC(m0), stats::AIC(m1), stats::AIC(m2)),
    BIC = c(stats::BIC(m0), stats::BIC(m1), stats::BIC(m2)),
    log_likelihood = c(
      as.numeric(stats::logLik(m0)),
      as.numeric(stats::logLik(m1)),
      as.numeric(stats::logLik(m2))
    ),
    singular = c(lme4::isSingular(m0), lme4::isSingular(m1), lme4::isSingular(m2))
  ) |>
    dplyr::left_join(
      lrt[, c("model", "Chisq", "Df", "Pr(>Chisq)")],
      by = "model"
    ) |>
    dplyr::rename(
      lrt_chisq = Chisq,
      lrt_df = Df,
      lrt_p_value = `Pr(>Chisq)`
    )

  icc <- performance::icc(m2)
  random_sd <- as.data.frame(lme4::VarCorr(m2))$sdcor[1]

  fit_summary <- tibble::tibble(
    run_id = analysis_validation$run_id,
    n_observations = stats::nobs(m2),
    n_clusters = length(unique(model_data$cluster_id)),
    n_claims = length(unique(model_data$claim_id)),
    random_intercept_sd = random_sd,
    icc_adjusted = unname(icc$ICC_adjusted),
    icc_unadjusted = unname(icc$ICC_unadjusted),
    converged = is.null(m2@optinfo$conv$lme4$messages),
    singular = lme4::isSingular(m2),
    optimizer = "bobyqa",
    formula = paste(deparse(stats::formula(m2)), collapse = " ")
  )

  coefficients <- broom.mixed::tidy(
    m2,
    effects = "fixed",
    conf.int = TRUE,
    exponentiate = TRUE
  ) |>
    dplyr::transmute(
      term,
      odds_ratio = estimate,
      conf_low = conf.low,
      conf_high = conf.high,
      log_odds = log(odds_ratio),
      std_error = std.error,
      statistic = statistic,
      p_value = p.value
    )

  emm <- emmeans::emmeans(
    m2,
    ~ evidence_condition * adaptation * family * size,
    type = "response"
  )

  emm_table <- as.data.frame(summary(emm)) |>
    tibble::as_tibble() |>
    dplyr::transmute(
      evidence_condition,
      adaptation,
      family,
      size,
      predicted_probability = prob,
      std_error = SE,
      ci_low = asymp.LCL,
      ci_high = asymp.UCL
    ) |>
    dplyr::arrange(family, size, adaptation, evidence_condition)

  emm_prob <- emmeans::regrid(emm, "response")
  grid <- as.data.frame(emm_prob@grid)

  contrast_probability <- function(name, plus, minus,
                                   equivalence_margin = NULL) {
    weights <- weights_plus_minus(nrow(grid), plus, minus)
    ct <- emmeans::contrast(
      emm_prob,
      method = stats::setNames(list(weights), name),
      adjust = "none"
    )
    ct_df <- as.data.frame(ct)
    estimate <- ct_df$estimate[1]
    se <- ct_df$SE[1]

    out <- tibble::tibble(
      hypothesis = name,
      estimate = estimate,
      std_error = se,
      ci_low = estimate - stats::qnorm(0.975) * se,
      ci_high = estimate + stats::qnorm(0.975) * se,
      z_value = ct_df$z.ratio[1],
      p_value = ct_df$p.value[1],
      n_plus = sum(plus),
      n_minus = sum(minus),
      equivalence_margin = NA_real_,
      p_tost = NA_real_
    )

    if (!is.null(equivalence_margin)) {
      margin <- abs(equivalence_margin)
      out$equivalence_margin <- margin
      out$p_tost <- max(
        stats::pnorm((estimate - margin) / se),
        stats::pnorm((estimate + margin) / se, lower.tail = FALSE)
      )
    }

    out
  }

  family_pairs <- utils::combn(c("ibm", "mistral", "qwen"), 2)
  size_levels <- c("small", "large")

  contrast_specs <- list(
    list("H1_E1_minus_E2", with(grid, evidence_condition == "E1"), with(grid, evidence_condition == "E2")),
    list("H2_E1_minus_E3", with(grid, evidence_condition == "E1"), with(grid, evidence_condition == "E3")),
    list("H3_E1_minus_E4", with(grid, evidence_condition == "E1"), with(grid, evidence_condition == "E4")),
    list(
      "H4_few_minus_zero_at_E1",
      with(grid, evidence_condition == "E1" & adaptation == "few_shot"),
      with(grid, evidence_condition == "E1" & adaptation == "zero_shot")
    ),
    list(
      "H8_large_minus_small_at_E1",
      with(grid, evidence_condition == "E1" & size == "large"),
      with(grid, evidence_condition == "E1" & size == "small")
    ),
    list(
      "H10_scale_by_evidence_did",
      with(grid, (evidence_condition == "E1" & size == "large") |
        (evidence_condition == "E0" & size == "small")),
      with(grid, (evidence_condition == "E0" & size == "large") |
        (evidence_condition == "E1" & size == "small"))
    )
  )

  for (family in c("ibm", "mistral", "qwen")) {
    plus <- grid$evidence_condition == "E1" &
      grid$size == "large" &
      grid$family == family
    minus <- grid$evidence_condition == "E1" &
      grid$size == "small" &
      grid$family == family
    contrast_specs[[length(contrast_specs) + 1L]] <- list(
      paste0("H8_", family, "_large_minus_small_at_E1"),
      plus,
      minus
    )
  }

  for (size in size_levels) {
    for (k in seq_len(ncol(family_pairs))) {
      fa <- family_pairs[1, k]
      fb <- family_pairs[2, k]
      plus <- grid$evidence_condition == "E1" &
        grid$size == size &
        grid$family == fa
      minus <- grid$evidence_condition == "E1" &
        grid$size == size &
        grid$family == fb
      contrast_specs[[length(contrast_specs) + 1L]] <- list(
        paste0("H5_", size, "_", fa, "_minus_", fb, "_at_E1"),
        plus,
        minus
      )
    }
  }

  for (k in seq_len(ncol(family_pairs))) {
    fa <- family_pairs[1, k]
    fb <- family_pairs[2, k]
    plus <- (grid$evidence_condition == "E1" &
      grid$size == "large" &
      grid$family == fa) |
      (grid$evidence_condition == "E1" &
        grid$size == "small" &
        grid$family == fb)
    minus <- (grid$evidence_condition == "E1" &
      grid$size == "small" &
      grid$family == fa) |
      (grid$evidence_condition == "E1" &
        grid$size == "large" &
        grid$family == fb)
    contrast_specs[[length(contrast_specs) + 1L]] <- list(
      paste0("H9_", fa, "_minus_", fb, "_scale_effect_at_E1"),
      plus,
      minus
    )
  }

  contrasts <- purrr::map_dfr(
    contrast_specs,
    ~ contrast_probability(
      .x[[1]],
      .x[[2]],
      .x[[3]],
      equivalence_margin = if (identical(.x[[1]], "H3_E1_minus_E4")) 0.05 else NULL
    )
  )

  evidence_by_cell <- as.data.frame(emmeans::contrast(
    emm_prob,
    method = "pairwise",
    simple = "evidence_condition",
    by = c("family", "size", "adaptation"),
    adjust = "none"
  )) |>
    tibble::as_tibble() |>
    dplyr::filter(contrast %in% c("E1 - E0", "E1 - E2", "E1 - E3", "E1 - E4")) |>
    dplyr::transmute(
      hypothesis = dplyr::recode(
        contrast,
        "E1 - E0" = "E1_minus_E0",
        "E1 - E2" = "E1_minus_E2",
        "E1 - E3" = "E1_minus_E3",
        "E1 - E4" = "E1_minus_E4"
      ),
      contrast,
      family,
      size,
      adaptation,
      evidence_condition = NA_character_,
      estimate,
      std_error = SE,
      ci_low = estimate - stats::qnorm(0.975) * SE,
      ci_high = estimate + stats::qnorm(0.975) * SE,
      z_value = z.ratio,
      p_value = p.value
    )

  adaptation_by_cell <- as.data.frame(emmeans::contrast(
    emm_prob,
    method = "pairwise",
    simple = "adaptation",
    by = c("family", "size", "evidence_condition"),
    adjust = "none"
  )) |>
    tibble::as_tibble() |>
    dplyr::filter(contrast == "zero_shot - few_shot", evidence_condition == "E1") |>
    dplyr::transmute(
      hypothesis = "H4_few_minus_zero",
      contrast = "few_shot - zero_shot",
      family,
      size,
      adaptation = NA_character_,
      evidence_condition = "E1",
      estimate = -estimate,
      std_error = SE,
      ci_low = -estimate - stats::qnorm(0.975) * SE,
      ci_high = -estimate + stats::qnorm(0.975) * SE,
      z_value = -z.ratio,
      p_value = p.value
    )

  contrasts_by_cell <- dplyr::bind_rows(
    evidence_by_cell,
    adaptation_by_cell
  ) |>
    dplyr::arrange(hypothesis, family, size, adaptation)

  readr::write_csv(
    comparison,
    out_path("04_mixed_model_comparison.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    fit_summary,
    out_path("04_mixed_model_fit.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    coefficients,
    out_path("04_mixed_model_coefficients.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    emm_table,
    out_path("04_mixed_model_emm.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    contrasts,
    out_path("04_mixed_model_contrasts.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    contrasts_by_cell,
    out_path("04_mixed_model_contrasts_by_cell.csv", subdir = "tables"),
    na = ""
  )

  jsonlite::write_json(
    list(
      schema_version = "v1",
      run_id = analysis_validation$run_id,
      generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
      models = unname(model_labels),
      formula_m2 = fit_summary$formula,
      n_observations = fit_summary$n_observations,
      n_clusters = fit_summary$n_clusters,
      converged = fit_summary$converged,
      singular = fit_summary$singular,
      icc_adjusted = fit_summary$icc_adjusted,
      optimizer = "bobyqa"
    ),
    out_path("04_mixed_model_manifest.json", subdir = "logs"),
    pretty = TRUE,
    auto_unbox = TRUE
  )

  message(sprintf(
    "Modelos mixtos ajustados: ICC=%.3f, AIC(m2)=%.1f.",
    fit_summary$icc_adjusted,
    comparison$AIC[comparison$model == "m2"]
  ))
}
