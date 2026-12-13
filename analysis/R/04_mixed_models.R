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

  fixed_rhs <- paste(
    "evidence_condition * adaptation",
    "family * size",
    "size * evidence_condition",
    "size * adaptation",
    sep = " + "
  )

  m0 <- fit_mixed(correct ~ 1 + (1 | cluster_id))
  m1 <- fit_mixed(
    correct ~ evidence_condition + adaptation + family + size + (1 | cluster_id)
  )
  m2 <- fit_mixed(
    as.formula(paste("correct ~", fixed_rhs, "+ (1 | cluster_id)"))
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

  ## Tests globales de familia de hipótesis ------------------------------
  joint_row <- function(df, hypothesis, term, by = NA_character_,
                        note = NA_character_) {
    statistic_columns <- intersect(
      c("F.ratio", "Chisq", "statistic"),
      names(df)
    )
    statistic_column <- if (length(statistic_columns) > 0L) {
      statistic_columns[[1]]
    } else {
      NA_character_
    }

    tibble::tibble(
      hypothesis = hypothesis,
      term = term,
      by = by,
      df1 = if ("df1" %in% names(df)) df$df1[[1]] else NA_real_,
      df2 = if ("df2" %in% names(df)) df$df2[[1]] else NA_real_,
      statistic = if (!is.na(statistic_column)) {
        df[[statistic_column]][[1]]
      } else {
        NA_real_
      },
      p_value = if ("p.value" %in% names(df)) df$p.value[[1]] else NA_real_,
      method = "emmeans joint test",
      note = note
    )
  }

  global_rows <- list()

  ## Test conjunto de las comparaciones por pares del factor.
  pairwise_joint <- function(factor_formula) {
    emm <- emmeans::emmeans(m2, factor_formula, type = "response")
    as.data.frame(
      emmeans::test(emmeans::contrast(emm, "pairwise"), joint = TRUE)
    )
  }

  jt_family <- pairwise_joint(~ family | size * evidence_condition)
  jt_family <- jt_family[
    jt_family$evidence_condition == "E1",
    ,
    drop = FALSE
  ]

  if (nrow(jt_family) > 0L) {
    for (i in seq_len(nrow(jt_family))) {
      global_rows[[length(global_rows) + 1L]] <- joint_row(
        jt_family[i, , drop = FALSE],
        paste0("H5_family_at_E1_", jt_family$size[[i]]),
        "family",
        by = as.character(jt_family$size[[i]]),
        note = paste(
          "Comparaciones por pares de familia con tamaño constante en E1"
        )
      )
    }
  }

  jt_adaptation <- pairwise_joint(~ adaptation | evidence_condition)
  jt_adaptation <- jt_adaptation[
    jt_adaptation$evidence_condition == "E1",
    ,
    drop = FALSE
  ]

  if (nrow(jt_adaptation) > 0L) {
    global_rows[[length(global_rows) + 1L]] <- joint_row(
      jt_adaptation[1, , drop = FALSE],
      "H4_adaptation_at_E1",
      "adaptation",
      by = "E1",
      note = "Contraste global few-shot - zero-shot en E1"
    )
  }

  jt_size <- pairwise_joint(~ size | evidence_condition)
  jt_size <- jt_size[
    jt_size$evidence_condition == "E1",
    ,
    drop = FALSE
  ]

  if (nrow(jt_size) > 0L) {
    global_rows[[length(global_rows) + 1L]] <- joint_row(
      jt_size[1, , drop = FALSE],
      "H8_size_at_E1",
      "size",
      by = "E1",
      note = "Contraste global escala grande - pequeña en E1"
    )
  }

  jt_terms <- as.data.frame(emmeans::joint_tests(m2))
  term_names <- if ("term" %in% names(jt_terms)) {
    jt_terms$term
  } else {
    jt_terms[["model term"]]
  }

  h9_terms <- jt_terms[
    grepl("family", term_names) & grepl("size", term_names),
    ,
    drop = FALSE
  ]
  if (nrow(h9_terms) > 0L) {
    global_rows[[length(global_rows) + 1L]] <- joint_row(
      h9_terms[1, , drop = FALSE],
      "H9_family_by_size_interaction",
      as.character(term_names[
        grepl("family", term_names) & grepl("size", term_names)
      ][[1]]),
      by = NA_character_,
      note = "Interacción global familia × escala"
    )
  }

  h10_terms <- jt_terms[
    grepl("size", term_names) & grepl("evidence_condition", term_names),
    ,
    drop = FALSE
  ]
  if (nrow(h10_terms) > 0L) {
    global_rows[[length(global_rows) + 1L]] <- joint_row(
      h10_terms[1, , drop = FALSE],
      "H10_size_by_evidence_interaction",
      as.character(term_names[
        grepl("size", term_names) & grepl("evidence_condition", term_names)
      ][[1]]),
      by = NA_character_,
      note = "Interacción global escala × condición de evidencia"
    )
  }

  global_tests <- dplyr::bind_rows(global_rows) |>
    dplyr::mutate(
      block = sub("_.*$", "", hypothesis),
      .before = 1
    )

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

  ## Sensibilidad del margen TOST ---------------------------------------
  tost_margins <- c(0.03, 0.05, 0.075, 0.10, 0.125)
  h3 <- contrasts[contrasts$hypothesis == "H3_E1_minus_E4", , drop = FALSE]

  tost_sensitivity <- if (nrow(h3) == 1L) {
    purrr::map_dfr(tost_margins, function(margin) {
      p_tost <- max(
        stats::pnorm((h3$estimate - margin) / h3$std_error),
        stats::pnorm(
          (h3$estimate + margin) / h3$std_error,
          lower.tail = FALSE
        )
      )

      tibble::tibble(
        source = "modelo mixto",
        margin = margin,
        estimate = h3$estimate,
        std_error = h3$std_error,
        ci_low = h3$ci_low,
        ci_high = h3$ci_high,
        p_tost = p_tost,
        equivalent = p_tost < 0.05
      )
    })
  } else {
    tibble::tibble()
  }

  ## Efectos aleatorios alternativos y diagnósticos ---------------------
  fit_variant <- function(formula) {
    tryCatch(
      list(model = fit_mixed(formula), error = NA_character_),
      error = function(e) list(model = NULL, error = conditionMessage(e))
    )
  }

  claim_fit <- fit_variant(
    as.formula(paste("correct ~", fixed_rhs, "+ (1 | claim_id)"))
  )
  nested_fit <- fit_variant(
    as.formula(paste(
      "correct ~", fixed_rhs, "+ (1 | cluster_id/claim_id)"
    ))
  )

  variant_models <- list(
    cluster = list(model = m2, error = NA_character_),
    claim = claim_fit,
    nested = nested_fit
  )

  random_effects_text <- function(model) {
    re <- as.data.frame(lme4::VarCorr(model))
    paste0(
      re$grp, " [", re$var1, "]: sd=",
      formatC(re$sdcor, digits = 3, format = "f"),
      collapse = "; "
    )
  }

  icc_value <- function(model) {
    tryCatch(
      unname(performance::icc(model)$ICC_adjusted),
      error = function(e) NA_real_
    )
  }

  random_effects_table <- purrr::map_dfr(
    names(variant_models),
    function(variant) {
      entry <- variant_models[[variant]]
      model <- entry$model

      if (is.null(model)) {
        return(tibble::tibble(
          variant = variant,
          formula = NA_character_,
          log_likelihood = NA_real_,
          aic = NA_real_,
          bic = NA_real_,
          n_parameters = NA_real_,
          singular = NA,
          converged = NA,
          icc_adjusted = NA_real_,
          random_effects = NA_character_,
          lrt_vs_cluster_chisq = NA_real_,
          lrt_df = NA_real_,
          lrt_p_value = NA_real_,
          note = entry$error
        ))
      }

      converged <- is.null(model@optinfo$conv$lme4$messages)
      chisq <- NA_real_
      lrt_df <- NA_real_
      lrt_p <- NA_real_

      if (identical(variant, "nested")) {
        lrt_nested <- tryCatch(
          stats::anova(m2, model),
          error = function(e) NULL
        )
        if (!is.null(lrt_nested) && nrow(lrt_nested) >= 2L) {
          chisq <- lrt_nested$Chisq[[2]]
          lrt_df <- lrt_nested$Df[[2]]
          lrt_p <- lrt_nested$`Pr(>Chisq)`[[2]]
        }
      }

      tibble::tibble(
        variant = variant,
        formula = paste(deparse(stats::formula(model)), collapse = " "),
        log_likelihood = as.numeric(stats::logLik(model)),
        aic = stats::AIC(model),
        bic = stats::BIC(model),
        n_parameters = attr(stats::logLik(model), "df"),
        singular = lme4::isSingular(model),
        converged = converged,
        icc_adjusted = icc_value(model),
        random_effects = random_effects_text(model),
        lrt_vs_cluster_chisq = chisq,
        lrt_df = lrt_df,
        lrt_p_value = lrt_p,
        note = entry$error
      )
    }
  )

  ## Sobredispersión: estimador de Pearson (no requiere DHARMa).
  pearson_dispersion <- function(model) {
    residuals <- stats::residuals(model, type = "pearson")
    df_residual <- stats::df.residual(model)
    chi_square <- sum(residuals^2)
    list(
      ratio = chi_square / df_residual,
      chi_square = chi_square,
      df_residual = df_residual,
      p_value = stats::pchisq(
        chi_square, df = df_residual, lower.tail = FALSE
      )
    )
  }

  dispersion <- pearson_dispersion(m2)
  dispersion_ratio <- dispersion$ratio
  dispersion_p <- dispersion$p_value

  ## Colinealidad: el modelo con interacciones infla estructuralmente los
  ## VIF de los términos principales, así que se informa también el modelo
  ## de solo efectos principales como referencia.
  collinearity_table <- function(model, label) {
    cc <- tryCatch(
      performance::check_collinearity(model),
      error = function(e) NULL
    )
    if (is.null(cc)) {
      return(NULL)
    }
    as.data.frame(cc) |>
      dplyr::transmute(
        model = label,
        term = Term,
        vif = VIF,
        se_factor = if ("SE_factor" %in% names(cc)) SE_factor else NA_real_,
        tolerance = if ("Tolerance" %in% names(cc)) Tolerance else NA_real_
      )
  }

  collinearity <- dplyr::bind_rows(
    collinearity_table(m2, "primary_con_interacciones"),
    collinearity_table(m1, "solo_efectos_principales")
  )

  max_vif <- if (
    nrow(collinearity) > 0L &&
      any(collinearity$model == "solo_efectos_principales")
  ) {
    max(
      collinearity$vif[collinearity$model == "solo_efectos_principales"],
      na.rm = TRUE
    )
  } else {
    NA_real_
  }
  max_vif_primary <- if (nrow(collinearity) > 0L) {
    max(
      collinearity$vif[collinearity$model == "primary_con_interacciones"],
      na.rm = TRUE
    )
  } else {
    NA_real_
  }

  convergence_messages <- m2@optinfo$conv$lme4$messages
  convergence_text <- if (is.null(convergence_messages)) {
    NA_character_
  } else {
    paste(convergence_messages, collapse = "; ")
  }

  diagnostics <- tibble::tibble(
    diagnostic = c(
      "n_observations", "n_clusters", "n_claims", "singular",
      "converged", "overdispersion_ratio", "overdispersion_p",
      "max_vif", "max_vif_primary_interactions", "convergence_messages"
    ),
    value = c(
      as.character(stats::nobs(m2)),
      as.character(length(unique(model_data$cluster_id))),
      as.character(length(unique(model_data$claim_id))),
      as.character(lme4::isSingular(m2)),
      as.character(is.null(m2@optinfo$conv$lme4$messages)),
      as.character(dispersion_ratio),
      as.character(dispersion_p),
      as.character(max_vif),
      as.character(max_vif_primary),
      convergence_text
    ),
    threshold = c(
      NA, NA, NA, NA, NA, "1.5", "0.05", "5", NA, NA
    ),
    note = c(
      rep(NA_character_, 6),
      "Pearson chi2/df; cola superior", 
      "VIF del modelo de solo efectos principales",
      "VIF inflado por los términos de interacción; no sustantivo",
      NA
    )
  ) |>
    dplyr::mutate(
      flag = dplyr::case_when(
        diagnostic == "singular" & value == "TRUE" ~ "revisar",
        diagnostic == "converged" & value == "FALSE" ~ "revisar",
        diagnostic == "overdispersion_ratio" &
          suppressWarnings(as.numeric(value)) > 1.5 ~ "revisar",
        diagnostic == "max_vif" &
          suppressWarnings(as.numeric(value)) > 5 ~ "revisar",
        TRUE ~ "ok"
      )
    )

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
  readr::write_csv(
    global_tests,
    out_path("04_mixed_model_global_tests.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    tost_sensitivity,
    out_path("04_mixed_model_tost_sensitivity.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    random_effects_table,
    out_path("04_mixed_model_random_effects.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    diagnostics,
    out_path("04_mixed_model_diagnostics.csv", subdir = "tables"),
    na = ""
  )
  if (nrow(collinearity) > 0L) {
    readr::write_csv(
      collinearity,
      out_path("04_mixed_model_collinearity.csv", subdir = "tables"),
      na = ""
    )
  }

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
      random_effect_variants = random_effects_table$variant,
      global_tests = global_tests$hypothesis,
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
