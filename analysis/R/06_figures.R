# analysis/R/06_figures.R
# Figuras del run activo. Lee las tablas ya generadas y no recalcula métricas.

read_out_table <- function(file, subdir = "tables", run = run_id) {
  path <- out_path(file, subdir = subdir, run = run)
  if (!fs::file_exists(path)) {
    message("Figura omitida: no existe ", path)
    return(NULL)
  }
  readr::read_csv(path, show_col_types = FALSE, progress = FALSE)
}

save_figure <- function(plot, filename, width = 8, height = 5) {
  ggplot2::ggsave(
    filename = out_path(filename, subdir = "figures"),
    plot = plot,
    width = width,
    height = height,
    dpi = 300,
    bg = "white"
  )
  invisible(plot)
}

model_levels <- c(
  "granite_2b", "granite_8b",
  "mistral_3b", "mistral_8b",
  "qwen_2b", "qwen_9b"
)
evidence_levels <- c("E0", "E1", "E2", "E3", "E4")
perturbation_levels <- c(
  "order:inverse", "order:random", "quantity:0.50", "quantity:0.25"
)
label_levels <- names(label_names)

model_factor <- function(x) {
  factor(x, levels = intersect(model_levels, unique(x)))
}
evidence_factor <- function(x) {
  factor(x, levels = intersect(evidence_levels, unique(x)))
}
perturbation_factor <- function(x) {
  factor(x, levels = intersect(perturbation_levels, unique(x)))
}
label_factor <- function(x) {
  factor(x, levels = label_levels)
}

model_palette <- stats::setNames(
  grDevices::hcl.colors(length(model_levels), "Dark 3"),
  model_levels
)

figures_written <- character()

## 1. Distribución de etiquetas reales ----------------------------------
label_distribution <- read_out_table("02_claims_label_distribution.csv")
if (!is.null(label_distribution)) {
  p <- ggplot2::ggplot(
    label_distribution,
    ggplot2::aes(x = stats::reorder(label, n), y = n, fill = label_factor(y_true_code))
  ) +
    ggplot2::geom_col(width = 0.7) +
    ggplot2::geom_text(
      ggplot2::aes(label = sprintf("%d (%.1f%%)", n, 100 * pct)),
      hjust = -0.1,
      size = 3.2
    ) +
    ggplot2::coord_flip(clip = "off") +
    ggplot2::scale_fill_manual(values = label_palette, name = "Clase") +
    ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = c(0, 0.15))) +
    ggplot2::labs(
      title = "Distribución de etiquetas reales",
      x = NULL, y = "Claims"
    ) +
    theme_tfm()

  save_figure(p, "06_fig_01_label_distribution.png", width = 8, height = 4.5)
  figures_written <- c(figures_written, "06_fig_01_label_distribution.png")
}

performance_condition <- read_out_table("02_performance_by_condition.csv")

## 2. Mapa de calor de macro-F1 -----------------------------------------
if (!is.null(performance_condition)) {
  if (identical(run_id, "full")) {
    d <- performance_condition |>
      dplyr::mutate(
        model_id = model_factor(model_id),
        evidence_condition = evidence_factor(evidence_condition)
      )

    p <- ggplot2::ggplot(
      d,
      ggplot2::aes(x = evidence_condition, y = model_id, fill = macro_f1)
    ) +
      ggplot2::geom_tile(color = "white", linewidth = 0.6) +
      ggplot2::geom_text(
        ggplot2::aes(label = sprintf("%.2f", macro_f1)),
        size = 2.9
      ) +
      ggplot2::facet_wrap(~adaptation, ncol = 2) +
      ggplot2::scale_fill_viridis_c(option = "C", name = "Macro-F1") +
      ggplot2::labs(
        title = "Macro-F1 por modelo y condición de evidencia",
        x = "Condición de evidencia", y = NULL
      ) +
      theme_tfm()

    save_figure(p, "06_fig_02_macro_f1_heatmap.png", width = 9, height = 4.8)
    figures_written <- c(figures_written, "06_fig_02_macro_f1_heatmap.png")

    p <- ggplot2::ggplot(
      d,
      ggplot2::aes(
        x = evidence_condition, y = macro_f1,
        color = model_id, group = model_id
      )
    ) +
      ggplot2::geom_line(linewidth = 0.7) +
      ggplot2::geom_point(size = 2) +
      ggplot2::facet_wrap(~adaptation, ncol = 2) +
      ggplot2::scale_color_manual(values = model_palette, name = "Modelo") +
      ggplot2::labs(
        title = "Perfil de macro-F1 a través de las condiciones de evidencia",
        x = "Condición de evidencia", y = "Macro-F1"
      ) +
      theme_tfm()

    save_figure(p, "06_fig_03_macro_f1_profile.png", width = 9, height = 4.8)
    figures_written <- c(figures_written, "06_fig_03_macro_f1_profile.png")
  } else {
    robustness_metrics <- read_out_table("05_robustness_condition_metrics.csv")
    if (!is.null(robustness_metrics)) {
      d <- robustness_metrics |>
        dplyr::filter(metric == "macro_f1_pert") |>
        dplyr::mutate(
          model_id = model_factor(model_id),
          perturbation = perturbation_factor(perturbation)
        )

      p <- ggplot2::ggplot(
        d,
        ggplot2::aes(x = perturbation, y = model_id, fill = observed)
      ) +
        ggplot2::geom_tile(color = "white", linewidth = 0.6) +
        ggplot2::geom_text(ggplot2::aes(label = sprintf("%.2f", observed)), size = 2.9) +
        ggplot2::facet_wrap(~adaptation, ncol = 2) +
        ggplot2::scale_fill_viridis_c(option = "C", name = "Macro-F1") +
        ggplot2::labs(
          title = "Macro-F1 bajo perturbaciones de evidencia",
          x = NULL, y = NULL
        ) +
        theme_tfm()

      save_figure(p, "06_fig_02_macro_f1_heatmap.png", width = 9, height = 4.8)
      figures_written <- c(figures_written, "06_fig_02_macro_f1_heatmap.png")
    }
  }
}

## 3. F1 por clase -------------------------------------------------------
class_metrics <- read_out_table("02_class_metrics_by_model.csv")
if (!is.null(class_metrics)) {
  d <- class_metrics |>
    dplyr::mutate(
      model_id = model_factor(model_id),
      label_code = label_factor(label_code)
    )

  p <- ggplot2::ggplot(
    d,
    ggplot2::aes(x = label_code, y = model_id, fill = f1)
  ) +
    ggplot2::geom_tile(color = "white", linewidth = 0.6) +
    ggplot2::geom_text(ggplot2::aes(label = sprintf("%.2f", f1)), size = 2.9) +
    ggplot2::scale_fill_viridis_c(option = "D", name = "F1") +
    ggplot2::labs(
      title = "F1 por clase y modelo",
      x = "Clase", y = NULL
    ) +
    theme_tfm()

  save_figure(p, "06_fig_04_class_f1.png", width = 8, height = 4.8)
  figures_written <- c(figures_written, "06_fig_04_class_f1.png")
}

## 4. Matrices de confusión ---------------------------------------------
confusion <- read_out_table("02_confusion_by_model.csv")
if (!is.null(confusion)) {
  d <- confusion |>
    dplyr::mutate(
      model_id = model_factor(model_id),
      truth = label_factor(truth),
      predicted = label_factor(predicted)
    )

  p <- ggplot2::ggplot(
    d,
    ggplot2::aes(x = predicted, y = truth, fill = prop_within_truth)
  ) +
    ggplot2::geom_tile(color = "white", linewidth = 0.6) +
    ggplot2::geom_text(
      ggplot2::aes(label = sprintf("%.0f%%", 100 * prop_within_truth)),
      size = 2.6
    ) +
    ggplot2::facet_wrap(~model_id, ncol = 3) +
    ggplot2::scale_fill_viridis_c(option = "B", name = "Proporción") +
    ggplot2::labs(
      title = "Matrices de confusión por modelo",
      x = "Etiqueta predicha", y = "Etiqueta real"
    ) +
    theme_tfm()

  save_figure(p, "06_fig_05_confusion.png", width = 9, height = 6)
  figures_written <- c(figures_written, "06_fig_05_confusion.png")
}

## 5. Diagramas de fiabilidad -------------------------------------------
calibration_bins <- read_out_table("02_calibration_bins.csv")
if (!is.null(calibration_bins)) {
  d <- calibration_bins |>
    dplyr::filter(n > 0)

  p <- ggplot2::ggplot(
    d,
    ggplot2::aes(x = mean_confidence, y = accuracy, color = model_id)
  ) +
    ggplot2::geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
    ggplot2::geom_line(linewidth = 0.6) +
    ggplot2::geom_point(size = 1.8) +
    ggplot2::facet_wrap(~model_id, ncol = 4) +
    ggplot2::coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    ggplot2::labs(
      title = "Diagramas de fiabilidad por modelo",
      x = "Confianza media", y = "Exactitud"
    ) +
    theme_tfm() +
    ggplot2::theme(legend.position = "none")

  save_figure(p, "06_fig_06_reliability.png", width = 10, height = 6)
  figures_written <- c(figures_written, "06_fig_06_reliability.png")
}

## 6. Intervalos bootstrap de macro-F1 ----------------------------------
bootstrap_metrics <- read_out_table("03_bootstrap_condition_metrics.csv")
if (!is.null(bootstrap_metrics)) {
  d <- bootstrap_metrics |>
    dplyr::filter(metric == "macro_f1") |>
    dplyr::mutate(
      model_id = model_factor(model_id),
      evidence_condition = evidence_factor(evidence_condition),
      perturbation = perturbation_factor(perturbation)
    )

  if (identical(run_id, "full")) {
    p <- ggplot2::ggplot(
      d,
      ggplot2::aes(
        x = observed, y = model_id,
        color = evidence_condition, shape = adaptation
      )
    ) +
      ggplot2::geom_errorbar(
        ggplot2::aes(xmin = ci_low, xmax = ci_high),
        width = 0.18,
        orientation = "y",
        position = ggplot2::position_dodge(width = 0.7)
      ) +
      ggplot2::geom_point(
        size = 2,
        position = ggplot2::position_dodge(width = 0.7)
      ) +
      ggplot2::scale_color_manual(values = evidence_palette, name = "Evidencia") +
      ggplot2::labs(
        title = "Macro-F1 con IC bootstrap al 95%",
        x = "Macro-F1", y = NULL
      ) +
      theme_tfm()
  } else {
    p <- ggplot2::ggplot(
      d,
      ggplot2::aes(
        x = observed, y = model_id,
        color = perturbation, shape = adaptation
      )
    ) +
      ggplot2::geom_errorbar(
        ggplot2::aes(xmin = ci_low, xmax = ci_high),
        width = 0.18,
        orientation = "y",
        position = ggplot2::position_dodge(width = 0.7)
      ) +
      ggplot2::geom_point(
        size = 2,
        position = ggplot2::position_dodge(width = 0.7)
      ) +
      ggplot2::scale_color_brewer(palette = "Dark2", name = "Perturbación") +
      ggplot2::labs(
        title = "Macro-F1 con IC bootstrap al 95%",
        x = "Macro-F1", y = NULL
      ) +
      theme_tfm()
  }

  save_figure(p, "06_fig_07_bootstrap_macro_f1.png", width = 9, height = 5)
  figures_written <- c(figures_written, "06_fig_07_bootstrap_macro_f1.png")
}

## 7. Distribución de etiquetas predichas -------------------------------
predicted_distribution <- predictions |>
  dplyr::filter(!is.na(y_pred_code)) |>
  dplyr::count(evidence_condition, adaptation, perturbation, y_pred_code, name = "n") |>
  dplyr::group_by(evidence_condition, adaptation, perturbation) |>
  dplyr::mutate(prop = n / sum(n)) |>
  dplyr::ungroup()

if (identical(run_id, "full")) {
  d <- predicted_distribution |>
    dplyr::mutate(evidence_condition = evidence_factor(evidence_condition))

  p <- ggplot2::ggplot(
    d,
    ggplot2::aes(x = evidence_condition, y = prop, fill = label_factor(y_pred_code))
  ) +
    ggplot2::geom_col(width = 0.75) +
    ggplot2::facet_wrap(~adaptation, ncol = 2) +
    ggplot2::scale_fill_manual(values = label_palette, name = "Predicción") +
    ggplot2::scale_y_continuous(labels = scales::percent) +
    ggplot2::labs(
      title = "Distribución de etiquetas predichas",
      x = "Condición de evidencia", y = "Proporción"
    ) +
    theme_tfm()
} else {
  d <- predicted_distribution |>
    dplyr::mutate(perturbation = perturbation_factor(perturbation))

  p <- ggplot2::ggplot(
    d,
    ggplot2::aes(x = perturbation, y = prop, fill = label_factor(y_pred_code))
  ) +
    ggplot2::geom_col(width = 0.75) +
    ggplot2::facet_wrap(~adaptation, ncol = 2) +
    ggplot2::scale_fill_manual(values = label_palette, name = "Predicción") +
    ggplot2::scale_y_continuous(labels = scales::percent) +
    ggplot2::labs(
      title = "Distribución de etiquetas predichas",
      x = NULL, y = "Proporción"
    ) +
    theme_tfm()
}

save_figure(p, "06_fig_08_predicted_labels.png", width = 9, height = 4.8)
figures_written <- c(figures_written, "06_fig_08_predicted_labels.png")

## 8. Robustez: estabilidad, degradación e incertidumbre ----------------
if (identical(run_id, "robustness")) {
  robustness_metrics <- read_out_table("05_robustness_condition_metrics.csv")

  if (!is.null(robustness_metrics)) {
    d <- robustness_metrics |>
      dplyr::filter(metric == "stability") |>
      dplyr::mutate(
        model_id = model_factor(model_id),
        perturbation = perturbation_factor(perturbation)
      )

    p <- ggplot2::ggplot(
      d,
      ggplot2::aes(
        x = perturbation, y = observed,
        color = model_id, group = model_id
      )
    ) +
      ggplot2::geom_errorbar(
        ggplot2::aes(ymin = ci_low, ymax = ci_high),
        width = 0.15,
        position = ggplot2::position_dodge(width = 0.5)
      ) +
      ggplot2::geom_point(
        size = 2,
        position = ggplot2::position_dodge(width = 0.5)
      ) +
      ggplot2::facet_wrap(~adaptation, ncol = 2) +
      ggplot2::scale_color_manual(values = model_palette, name = "Modelo") +
      ggplot2::scale_y_continuous(labels = scales::percent) +
      ggplot2::labs(
        title = "Estabilidad de la etiqueta frente a perturbaciones",
        x = NULL, y = "Proporción de predicciones estables"
      ) +
      theme_tfm()

    save_figure(p, "06_fig_09_robustness_stability.png", width = 9, height = 4.8)
    figures_written <- c(figures_written, "06_fig_09_robustness_stability.png")

    d <- robustness_metrics |>
      dplyr::filter(metric == "delta_macro_f1") |>
      dplyr::mutate(
        model_id = model_factor(model_id),
        perturbation = perturbation_factor(perturbation)
      )

    p <- ggplot2::ggplot(
      d,
      ggplot2::aes(
        x = perturbation, y = observed,
        color = model_id, group = model_id
      )
    ) +
      ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
      ggplot2::geom_errorbar(
        ggplot2::aes(ymin = ci_low, ymax = ci_high),
        width = 0.15,
        position = ggplot2::position_dodge(width = 0.5)
      ) +
      ggplot2::geom_point(
        size = 2,
        position = ggplot2::position_dodge(width = 0.5)
      ) +
      ggplot2::facet_wrap(~adaptation, ncol = 2) +
      ggplot2::scale_color_manual(values = model_palette, name = "Modelo") +
      ggplot2::labs(
        title = "Cambio de macro-F1 respecto a la condición original",
        x = NULL, y = "Macro-F1 perturbado - original"
      ) +
      theme_tfm()

    save_figure(p, "06_fig_10_robustness_delta_f1.png", width = 9, height = 4.8)
    figures_written <- c(figures_written, "06_fig_10_robustness_delta_f1.png")

    d <- robustness_metrics |>
      dplyr::filter(metric %in% c("delta_confidence", "delta_entropy")) |>
      dplyr::mutate(
        model_id = model_factor(model_id),
        perturbation = perturbation_factor(perturbation),
        metric = dplyr::recode(
          metric,
          "delta_confidence" = "Cambio de confianza",
          "delta_entropy" = "Cambio de entropía"
        )
      )

    p <- ggplot2::ggplot(
      d,
      ggplot2::aes(
        x = perturbation, y = observed,
        color = model_id, group = model_id
      )
    ) +
      ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
      ggplot2::geom_errorbar(
        ggplot2::aes(ymin = ci_low, ymax = ci_high),
        width = 0.15,
        position = ggplot2::position_dodge(width = 0.5)
      ) +
      ggplot2::geom_point(
        size = 2,
        position = ggplot2::position_dodge(width = 0.5)
      ) +
      ggplot2::facet_wrap(~metric, ncol = 2, scales = "free_y") +
      ggplot2::scale_color_manual(values = model_palette, name = "Modelo") +
      ggplot2::labs(
        title = "Cambios en confianza y entropía predictiva",
        x = NULL, y = "Diferencia respecto a la condición original"
      ) +
      theme_tfm()

    save_figure(p, "06_fig_11_robustness_uncertainty.png", width = 9, height = 4.8)
    figures_written <- c(figures_written, "06_fig_11_robustness_uncertainty.png")
  }

  transition <- read_out_table("05_transition_overall.csv")
  if (!is.null(transition)) {
    d <- transition |>
      dplyr::mutate(
        perturbation = perturbation_factor(perturbation),
        pred_base = label_factor(pred_base),
        pred_pert = label_factor(pred_pert)
      )

    p <- ggplot2::ggplot(
      d,
      ggplot2::aes(x = pred_pert, y = pred_base, fill = prop_within_pred_base)
    ) +
      ggplot2::geom_tile(color = "white", linewidth = 0.6) +
      ggplot2::geom_text(
        ggplot2::aes(label = sprintf("%.0f%%", 100 * prop_within_pred_base)),
        size = 2.6
      ) +
      ggplot2::facet_wrap(~perturbation, ncol = 2) +
      ggplot2::scale_fill_viridis_c(option = "B", name = "Proporción") +
      ggplot2::labs(
        title = "Matrices de transición de etiquetas predichas",
        x = "Predicción perturbada", y = "Predicción original"
      ) +
      theme_tfm()

    save_figure(p, "06_fig_12_transition.png", width = 9, height = 6)
    figures_written <- c(figures_written, "06_fig_12_transition.png")
  }
}

## 9. Calibración por clase y por corrección ---------------------------
calibration_class <- read_out_table("02_calibration_by_class.csv")
if (!is.null(calibration_class)) {
  d <- calibration_class |>
    dplyr::mutate(label_code = label_factor(label_code))

  p <- ggplot2::ggplot(
    d,
    ggplot2::aes(
      x = mean_p_true, y = accuracy,
      color = label_code, shape = model_id
    )
  ) +
    ggplot2::geom_abline(
      slope = 1, intercept = 0,
      linetype = "dashed", color = "grey50"
    ) +
    ggplot2::geom_point(size = 2.4) +
    ggplot2::coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    ggplot2::scale_color_manual(values = label_palette, name = "Clase") +
    ggplot2::labs(
      title = "Calibración específica por clase",
      subtitle = "Probabilidad media asignada a la clase frente a su recall",
      x = "Probabilidad media de la clase verdadera",
      y = "Recall"
    ) +
    theme_tfm()

  save_figure(p, "06_fig_13_calibration_by_class.png", width = 8, height = 5)
  figures_written <- c(
    figures_written, "06_fig_13_calibration_by_class.png"
  )
}

confidence_by_correctness <- predictions |>
  dplyr::filter(
    !is.na(predicted_confidence),
    !is.na(is_correct),
    evaluable
  ) |>
  dplyr::mutate(
    outcome = dplyr::if_else(is_correct, "Acierto", "Error"),
    outcome = factor(outcome, levels = c("Acierto", "Error"))
  )

if (nrow(confidence_by_correctness) > 0L) {
  p <- ggplot2::ggplot(
    confidence_by_correctness,
    ggplot2::aes(x = outcome, y = predicted_confidence, fill = outcome)
  ) +
    ggplot2::geom_violin(
      trim = FALSE, alpha = 0.55, colour = NA, scale = "width"
    ) +
    ggplot2::geom_boxplot(
      width = 0.16, outlier.shape = NA, alpha = 0.85
    ) +
    ggplot2::scale_fill_manual(
      values = c("Acierto" = "#009E73", "Error" = "#D55E00"),
      name = NULL
    ) +
    ggplot2::labs(
      title = "Confianza en aciertos y errores",
      subtitle = "Distribución de la probabilidad máxima predicha",
      x = NULL, y = "Confianza"
    ) +
    theme_tfm() +
    ggplot2::theme(legend.position = "none")

  save_figure(
    p, "06_fig_14_confidence_correct_incorrect.png",
    width = 7, height = 5
  )
  figures_written <- c(
    figures_written, "06_fig_14_confidence_correct_incorrect.png"
  )
}

## 10. Sensibilidad de robustez por n_qa -------------------------------
if (identical(run_id, "robustness")) {
  nqa_sensitivity <- read_out_table("05_robustness_nqa_sensitivity.csv")
  if (!is.null(nqa_sensitivity)) {
    d <- nqa_sensitivity |>
      dplyr::filter(grepl("^H[67]_", hypothesis)) |>
      dplyr::mutate(
        block = sub("_.*$", "", hypothesis),
        subset = factor(
          subset,
          levels = c("all", "n_qa>=2", "n_qa>=3", "n_qa>=4")
        )
      )

    p <- ggplot2::ggplot(
      d,
      ggplot2::aes(
        x = estimate, y = stats::reorder(hypothesis, estimate),
        color = subset
      )
    ) +
      ggplot2::geom_vline(
        xintercept = 0, linetype = "dashed", color = "grey50"
      ) +
      ggplot2::geom_errorbar(
        ggplot2::aes(xmin = ci_low, xmax = ci_high),
        width = 0.15,
        orientation = "y",
        position = ggplot2::position_dodge(width = 0.6)
      ) +
      ggplot2::geom_point(
        size = 2,
        position = ggplot2::position_dodge(width = 0.6)
      ) +
      ggplot2::facet_wrap(~block, ncol = 1, scales = "free_y") +
      ggplot2::scale_color_brewer(palette = "Dark2", name = "Subconjunto") +
      ggplot2::labs(
        title = "Sensibilidad de H6/H7 según la evidencia disponible",
        subtitle = "Claims con al menos 2, 3 o 4 pares QA originales",
        x = "Estimación", y = NULL
      ) +
      theme_tfm()

    save_figure(
      p, "06_fig_15_robustness_nqa_sensitivity.png",
      width = 10, height = 7
    )
    figures_written <- c(
      figures_written, "06_fig_15_robustness_nqa_sensitivity.png"
    )
  }
}

message(sprintf(
  "Figuras escritas en %s (%d).",
  out_path(subdir = "figures"),
  length(figures_written)
))
