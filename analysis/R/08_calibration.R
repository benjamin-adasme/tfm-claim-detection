# analysis/R/08_calibration.R
# Integración de temperature scaling (calib -> dev) en tablas y figuras.

calibration_tables <- c(
  temperatures = "temperatures.csv",
  dev_by_model = "dev_calibration_by_model.csv",
  dev_by_condition = "dev_calibration_by_condition.csv",
  dev_by_class = "dev_calibration_by_class.csv",
  reliability_bins = "dev_reliability_bins.csv"
)

calibration_read_table <- function(file) {
  path <- calibration_input_path(file)
  if (!fs::file_exists(path)) {
    return(NULL)
  }
  readr::read_csv(path, show_col_types = FALSE, progress = FALSE)
}

calibration_model_levels <- c(
  "granite_2b", "granite_8b",
  "mistral_3b", "mistral_8b",
  "qwen_2b", "qwen_9b"
)

calibration_model_factor <- function(x) {
  factor(x, levels = intersect(calibration_model_levels, unique(x)))
}

calibration_evidence_factor <- function(x) {
  factor(x, levels = c("E0", "E1", "E2", "E3", "E4"))
}

calibration_save_figure <- function(plot, filename, width = 8, height = 5) {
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

run_temperature_calibration_analysis <- function() {
  if (!identical(run_id, "full")) {
    message(
      "Temperature scaling se omite para el run '", run_id,
      "' (solo aplica a full)."
    )
    return(invisible(NULL))
  }

  inputs <- purrr::map(
    calibration_tables,
    calibration_read_table
  )
  missing_tables <- names(inputs)[purrr::map_lgl(inputs, is.null)]

  if (length(missing_tables) > 0) {
    message(
      "Temperature scaling omitido: faltan tablas en ",
      calibration_input_dir, " (",
      paste(missing_tables, collapse = ", "), ")."
    )
    return(invisible(NULL))
  }

  temperatures <- inputs$temperatures
  by_model <- inputs$dev_by_model
  by_condition <- inputs$dev_by_condition
  by_class <- inputs$dev_by_class
  reliability <- inputs$reliability_bins

  ## Tablas --------------------------------------------------------------

  temperatures_out <- temperatures |>
    dplyr::mutate(
      boundary_solution = at_bound,
      calibration_note = dplyr::if_else(
        at_bound,
        paste(
          "T en el límite superior del optimizador:",
          "saturación hacia probabilidad uniforme, no óptimo finito"
        ),
        "Óptimo interior"
      )
    )

  by_model_out <- by_model |>
    dplyr::left_join(
      temperatures |>
        dplyr::select(model_id, at_bound),
      by = "model_id"
    ) |>
    dplyr::rename(boundary_solution = at_bound) |>
    dplyr::relocate(boundary_solution, .after = T)

  summarise_condition_metrics <- function(data) {
    data |>
      dplyr::summarise(
        n_conditions = dplyr::n(),
        n_nll_improved = sum(delta_nll < 0, na.rm = TRUE),
        share_nll_improved = mean(delta_nll < 0, na.rm = TRUE),
        n_ece_improved = sum(delta_ece < 0, na.rm = TRUE),
        share_ece_improved = mean(delta_ece < 0, na.rm = TRUE),
        mean_delta_nll = mean(delta_nll, na.rm = TRUE),
        median_delta_nll = stats::median(delta_nll, na.rm = TRUE),
        worst_delta_nll = max(delta_nll, na.rm = TRUE),
        best_delta_nll = min(delta_nll, na.rm = TRUE),
        mean_delta_ece = mean(delta_ece, na.rm = TRUE),
        worst_delta_ece = max(delta_ece, na.rm = TRUE)
      )
  }

  overall_summary <- summarise_condition_metrics(by_condition) |>
    dplyr::mutate(
      scope = "overall",
      model_id = "all",
      family = "all",
      size = "all",
      .before = 1
    )

  by_model_summary <- by_condition |>
    dplyr::group_by(model_id, family, size) |>
    dplyr::group_modify(~ summarise_condition_metrics(.x)) |>
    dplyr::ungroup() |>
    dplyr::mutate(scope = "model", .before = 1)

  condition_summary <- dplyr::bind_rows(
    overall_summary,
    by_model_summary
  ) |>
    dplyr::arrange(scope, model_id)

  readr::write_csv(
    temperatures_out,
    out_path("08_calibration_temperatures.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    by_model_out,
    out_path("08_calibration_dev_by_model.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    by_condition,
    out_path("08_calibration_by_condition.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    by_class,
    out_path("08_calibration_by_class.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    reliability,
    out_path("08_calibration_reliability_bins.csv", subdir = "tables"),
    na = ""
  )
  readr::write_csv(
    condition_summary,
    out_path("08_calibration_summary.csv", subdir = "tables"),
    na = ""
  )

  ## Figuras -------------------------------------------------------------

  d_temps <- temperatures_out |>
    dplyr::mutate(
      model_id = calibration_model_factor(model_id),
      boundary = dplyr::if_else(
        boundary_solution,
        "Límite T_max (uniforme)",
        "Óptimo interior"
      )
    )

  p <- ggplot2::ggplot(
    d_temps,
    ggplot2::aes(x = model_id, y = T, fill = boundary)
  ) +
    ggplot2::geom_col(width = 0.7) +
    ggplot2::geom_text(
      ggplot2::aes(label = formatC(T, format = "f", digits = 2)),
      vjust = -0.35,
      size = 3
    ) +
    ggplot2::scale_y_log10(
      breaks = c(1, 2, 5, 10, 20, 50, 100, 500, 1000)
    ) +
    ggplot2::scale_fill_manual(
      values = c(
        "Óptimo interior" = "#0072B2",
        "Límite T_max (uniforme)" = "#D55E00"
      ),
      name = NULL
    ) +
    ggplot2::labs(
      title = "Temperaturas estimadas por modelo",
      subtitle = paste(
        "Un T por modelo ajustado en calib;",
        "T en el límite superior indica saturación a uniforme"
      ),
      x = NULL,
      y = "T (escala logarítmica)"
    ) +
    theme_tfm() +
    ggplot2::theme(
      axis.text.x = ggplot2::element_text(angle = 30, hjust = 1)
    )

  calibration_save_figure(
    p, "08_fig_01_temperatures.png", width = 8, height = 5
  )

  d_bins <- reliability |>
    dplyr::filter(n > 0) |>
    dplyr::mutate(
      model_id = calibration_model_factor(model_id),
      variant = factor(
        variant,
        levels = c("raw", "calibrated"),
        labels = c("Raw", "Calibrada")
      )
    )

  p <- ggplot2::ggplot(
    d_bins,
    ggplot2::aes(
      x = mean_confidence, y = accuracy,
      color = variant, shape = variant, group = variant
    )
  ) +
    ggplot2::geom_abline(
      slope = 1, intercept = 0, linetype = "dashed", color = "grey50"
    ) +
    ggplot2::geom_line(linewidth = 0.5) +
    ggplot2::geom_point(size = 1.8) +
    ggplot2::facet_wrap(~model_id, ncol = 3) +
    ggplot2::coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    ggplot2::scale_color_manual(
      values = c("Raw" = "#D55E00", "Calibrada" = "#0072B2"),
      name = NULL
    ) +
    ggplot2::labs(
      title = "Diagramas de fiabilidad antes y después de temperature scaling",
      x = "Confianza media",
      y = "Exactitud"
    ) +
    theme_tfm()

  calibration_save_figure(
    p, "08_fig_02_reliability_before_after.png", width = 10, height = 7
  )

  d_condition <- by_condition |>
    dplyr::mutate(
      model_id = calibration_model_factor(model_id),
      evidence_condition = calibration_evidence_factor(evidence_condition)
    )

  p <- ggplot2::ggplot(
    d_condition,
    ggplot2::aes(x = evidence_condition, y = model_id, fill = delta_nll)
  ) +
    ggplot2::geom_tile(color = "white", linewidth = 0.6) +
    ggplot2::geom_text(
      ggplot2::aes(label = sprintf("%+.2f", delta_nll)),
      size = 2.5
    ) +
    ggplot2::facet_wrap(~adaptation, ncol = 2) +
    ggplot2::scale_fill_gradient2(
      low = "#0072B2", mid = "white", high = "#D55E00",
      midpoint = 0, name = "Δ NLL"
    ) +
    ggplot2::labs(
      title = "Cambio en NLL por condición en dev",
      subtitle = paste(
        "Negativo indica mejora; T ajustado en calib.",
        "El T global por modelo degrada algunas celdas de E1"
      ),
      x = "Condición de evidencia",
      y = NULL
    ) +
    theme_tfm()

  calibration_save_figure(
    p, "08_fig_03_nll_delta_by_condition.png", width = 9, height = 5
  )

  d_class <- by_class |>
    dplyr::select(
      model_id, y_true_code, gap_raw, gap_cal
    ) |>
    tidyr::pivot_longer(
      cols = c(gap_raw, gap_cal),
      names_to = "variant",
      values_to = "gap"
    ) |>
    dplyr::mutate(
      model_id = calibration_model_factor(model_id),
      y_true_code = factor(
        y_true_code,
        levels = names(label_names)
      ),
      variant = factor(
        variant,
        levels = c("gap_raw", "gap_cal"),
        labels = c("Raw", "Calibrada")
      )
    )

  p <- ggplot2::ggplot(
    d_class,
    ggplot2::aes(x = gap, y = y_true_code, color = variant, shape = variant)
  ) +
    ggplot2::geom_vline(
      xintercept = 0, linetype = "dashed", color = "grey50"
    ) +
    ggplot2::geom_point(
      size = 2.4, position = ggplot2::position_dodge(width = 0.4)
    ) +
    ggplot2::facet_wrap(~model_id, ncol = 3) +
    ggplot2::scale_color_manual(
      values = c("Raw" = "#D55E00", "Calibrada" = "#0072B2"),
      name = NULL
    ) +
    ggplot2::labs(
      title = "Sesgo residual por clase antes y después",
      subtitle = "Brecha = prevalencia de la clase - probabilidad media asignada",
      x = "Brecha de calibración por clase",
      y = "Clase verdadera"
    ) +
    theme_tfm()

  calibration_save_figure(
    p, "08_fig_04_class_gaps_before_after.png", width = 10, height = 7
  )

  ## Manifiesto ----------------------------------------------------------

  input_files_existing <- vapply(
    calibration_tables,
    function(file) as.character(calibration_input_path(file)),
    character(1)
  )
  input_manifest <- lapply(
    input_files_existing,
    function(path) {
      list(
        path = path,
        md5 = unname(tools::md5sum(path))
      )
    }
  )

  boundary_models <- temperatures_out$model_id[temperatures_out$at_bound]
  manifest <- list(
    run_id = run_id,
    generated_at = format(
      Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"
    ),
    input_dir = as.character(calibration_input_dir),
    inputs = input_manifest,
    n_models = nrow(temperatures_out),
    n_conditions = nrow(by_condition),
    n_class_rows = nrow(by_class),
    boundary_models = boundary_models,
    conditions_nll_improved = sum(by_condition$delta_nll < 0, na.rm = TRUE),
    conditions_total = nrow(by_condition),
    note = paste(
      "T en el límite superior del optimizador (T_max) representa",
      "saturación hacia una distribución uniforme, no un óptimo finito;",
      "las predicciones y métricas de clasificación no cambian."
    )
  )

  jsonlite::write_json(
    manifest,
    out_path("08_calibration_manifest.json", subdir = "logs"),
    pretty = TRUE,
    auto_unbox = TRUE
  )

  message(sprintf(
    "Calibración integrada: %d modelos, %d condiciones (%d con mejora NLL).",
    nrow(temperatures_out),
    nrow(by_condition),
    sum(by_condition$delta_nll < 0, na.rm = TRUE)
  ))

  invisible(manifest)
}

run_temperature_calibration_analysis()
