# analysis/R/01_load_data.R
# Responsabilidad: leer, tipar y validar las tablas analíticas del export.

analysis_schema_version <- "v1"

prediction_col_types <- readr::cols(
  run_id                  = readr::col_character(),
  schema_version          = readr::col_character(),
  experiment_scope        = readr::col_character(),
  experiment_id           = readr::col_character(),
  claim_id                = readr::col_character(),
  condition_id            = readr::col_character(),
  condition_key           = readr::col_character(),
  sample_key              = readr::col_character(),
  perturbation            = readr::col_character(),
  model_id                = readr::col_character(),
  family                  = readr::col_character(),
  size                    = readr::col_character(),
  adaptation              = readr::col_character(),
  evidence_condition      = readr::col_character(),
  experiment_type         = readr::col_character(),
  evidence_order          = readr::col_character(),
  evidence_quantity       = readr::col_double(),
  n_qa                    = readr::col_double(),
  y_true                  = readr::col_character(),
  y_true_code             = readr::col_character(),
  y_pred_code             = readr::col_character(),
  y_pred                  = readr::col_character(),
  y_pred_logits_code      = readr::col_character(),
  evaluable               = readr::col_logical(),
  is_correct              = readr::col_logical(),
  p_a                     = readr::col_double(),
  p_b                     = readr::col_double(),
  p_c                     = readr::col_double(),
  p_d                     = readr::col_double(),
  logit_a                 = readr::col_double(),
  logit_b                 = readr::col_double(),
  logit_c                 = readr::col_double(),
  logit_d                 = readr::col_double(),
  predicted_confidence    = readr::col_double(),
  valid_output            = readr::col_logical(),
  parse_valid             = readr::col_logical(),
  error_type              = readr::col_character(),
  input_tokens            = readr::col_double(),
  output_tokens           = readr::col_double(),
  latency                 = readr::col_double(),
  cluster_id              = readr::col_double(),
  seed                    = readr::col_double()
)

claims_col_types <- readr::cols(
  claim_id            = readr::col_character(),
  split               = readr::col_character(),
  claim               = readr::col_character(),
  label               = readr::col_character(),
  y_true_code         = readr::col_character(),
  cluster_id          = readr::col_double(),
  cluster_size        = readr::col_double(),
  claim_date          = readr::col_character(),
  speaker             = readr::col_character(),
  location_ISO_code   = readr::col_character()
)

clusters_col_types <- readr::cols(
  cluster_id = readr::col_double(),
  n_claims   = readr::col_double(),
  claim_ids  = readr::col_character()
)

validate_analysis_run <- function(predictions, claims, clusters, manifest, run = run_id) {
  fail <- function(...) stop(..., call. = FALSE)

  ## Versión del contrato ------------------------------------------------
  manifest_schema <- as.character(manifest$schema_version)
  if (length(manifest_schema) != 1L || !identical(manifest_schema, analysis_schema_version)) {
    fail(
      "schema_version inesperada en analysis_manifest.json: ",
      paste(manifest_schema, collapse = ", "),
      " (esperada: ", analysis_schema_version, ")."
    )
  }

  pred_schema <- unique(predictions$schema_version)
  if (length(pred_schema) != 1L || !identical(pred_schema, analysis_schema_version)) {
    fail("schema_version inesperada en predictions.csv.")
  }

  ## Columnas esperadas --------------------------------------------------
  expected_cols <- list(
    predictions = names(prediction_col_types$cols),
    claims      = names(claims_col_types$cols),
    clusters    = names(clusters_col_types$cols)
  )

  if (!is.null(manifest$schema$predictions)) {
    expected_cols$predictions <- as.character(manifest$schema$predictions)
  }
  if (!is.null(manifest$schema$claims)) {
    expected_cols$claims <- as.character(manifest$schema$claims)
  }
  if (!is.null(manifest$schema$clusters)) {
    expected_cols$clusters <- as.character(manifest$schema$clusters)
  }

  actual_tables <- list(
    predictions = predictions,
    claims      = claims,
    clusters    = clusters
  )

  for (table_name in names(expected_cols)) {
    actual <- names(actual_tables[[table_name]])
    missing <- setdiff(expected_cols[[table_name]], actual)
    extra <- setdiff(actual, expected_cols[[table_name]])

    if (length(missing) > 0) {
      fail("Faltan columnas en ", table_name, ".csv: ", paste(missing, collapse = ", "), ".")
    }
    if (length(extra) > 0) {
      fail("Columnas no esperadas en ", table_name, ".csv: ", paste(extra, collapse = ", "), ".")
    }
  }

  ## Consistencia con el manifiesto --------------------------------------
  if (!is.null(manifest$validation$rows)) {
    expected_rows <- as.integer(manifest$validation$rows)
    if (nrow(predictions) != expected_rows) {
      fail(
        "predictions.csv tiene ", nrow(predictions),
        " filas; el manifiesto declara ", expected_rows, "."
      )
    }
  }

  pred_run <- unique(predictions$run_id)
  manifest_run <- as.character(manifest$run_id)

  if (length(pred_run) != 1L) {
    fail("predictions.csv contiene más de un run_id.")
  }
  if (!identical(pred_run, manifest_run)) {
    fail(
      "run_id de predictions.csv (", pred_run,
      ") no coincide con el del manifiesto (", manifest_run, ")."
    )
  }
  if (!identical(pred_run, run) && !startsWith(pred_run, paste0(run, "@"))) {
    warning(
      "Se ha cargado el run '", pred_run, "' desde el directorio del run '", run, "'.",
      call. = FALSE
    )
  }

  ## Claves --------------------------------------------------------------
  if (anyDuplicated(predictions$experiment_id)) {
    fail("experiment_id duplicado en predictions.csv.")
  }

  prediction_key <- paste(predictions$claim_id, predictions$condition_key, sep = "\r")
  if (anyDuplicated(prediction_key)) {
    fail("Combinación duplicada de claim_id + condition_key en predictions.csv.")
  }

  if (anyDuplicated(claims$claim_id)) {
    fail("claim_id duplicado en claims.csv.")
  }
  if (anyDuplicated(clusters$cluster_id)) {
    fail("cluster_id duplicado en clusters.csv.")
  }

  ## Integridad referencial ----------------------------------------------
  unknown_claims <- setdiff(unique(predictions$claim_id), claims$claim_id)
  if (length(unknown_claims) > 0) {
    fail(
      "Hay claim_id en predictions.csv que no existen en claims.csv: ",
      paste(unknown_claims, collapse = ", "), "."
    )
  }

  unknown_clusters <- setdiff(unique(claims$cluster_id), clusters$cluster_id)
  if (length(unknown_clusters) > 0) {
    fail(
      "Hay cluster_id en claims.csv que no existen en clusters.csv: ",
      paste(unknown_clusters, collapse = ", "), "."
    )
  }

  claim_idx <- match(predictions$claim_id, claims$claim_id)

  if (any(predictions$y_true_code != claims$y_true_code[claim_idx], na.rm = TRUE)) {
    fail("y_true_code de predictions.csv no coincide con claims.csv.")
  }
  if (any(predictions$y_true != claims$label[claim_idx], na.rm = TRUE)) {
    fail("y_true de predictions.csv no coincide con label de claims.csv.")
  }
  if (any(predictions$cluster_id != claims$cluster_id[claim_idx], na.rm = TRUE)) {
    fail("cluster_id de predictions.csv no coincide con claims.csv.")
  }

  ## Etiquetas canónicas -------------------------------------------------
  if (!exists("label_names", inherits = TRUE)) {
    fail("No está definido label_names; sourcea 00_setup.R antes de cargar los datos.")
  }

  valid_codes <- names(label_names)
  bad_true <- setdiff(unique(claims$y_true_code), valid_codes)
  if (length(bad_true) > 0) {
    fail("Códigos de etiqueta no válidos en claims.csv: ", paste(bad_true, collapse = ", "), ".")
  }

  expected_labels <- unname(label_names[claims$y_true_code])
  if (any(claims$label != expected_labels, na.rm = TRUE)) {
    fail("label no coincide con y_true_code en claims.csv.")
  }

  bad_pred <- setdiff(unique(stats::na.omit(predictions$y_pred_code)), valid_codes)
  if (length(bad_pred) > 0) {
    fail("Códigos de predicción no válidos en predictions.csv: ", paste(bad_pred, collapse = ", "), ".")
  }

  ## Coherencia de métricas ---------------------------------------------
  probs <- as.matrix(predictions[c("p_a", "p_b", "p_c", "p_d")])
  if (any(probs < 0 | probs > 1, na.rm = TRUE)) {
    fail("Hay probabilidades fuera del intervalo [0, 1] en predictions.csv.")
  }

  expected_correct <- predictions$y_true_code == predictions$y_pred_code
  if (any(predictions$is_correct != expected_correct, na.rm = TRUE)) {
    fail("is_correct no coincide con y_true_code == y_pred_code.")
  }

  ## Tamaños de cluster --------------------------------------------------
  cluster_counts <- table(claims$cluster_id)
  expected_cluster_sizes <- as.integer(cluster_counts[as.character(clusters$cluster_id)])

  if (any(is.na(expected_cluster_sizes))) {
    fail("Hay clusters sin claims en clusters.csv.")
  }
  if (any(clusters$n_claims != expected_cluster_sizes)) {
    fail("n_claims de clusters.csv no coincide con el número de claims.")
  }

  expected_claim_cluster_sizes <- clusters$n_claims[match(claims$cluster_id, clusters$cluster_id)]
  if (any(claims$cluster_size != expected_claim_cluster_sizes, na.rm = TRUE)) {
    fail("cluster_size de claims.csv no coincide con clusters.csv.")
  }

  list(
    run_id = pred_run,
    rows = nrow(predictions),
    claims = nrow(claims),
    clusters = nrow(clusters),
    models = sort(unique(predictions$model_id)),
    conditions = length(unique(predictions$condition_key)),
    sample_keys = length(unique(predictions$sample_key)),
    by_experiment_type = as.list(table(predictions$experiment_type)),
    by_model = as.list(table(predictions$model_id))
  )
}

write_input_manifest <- function(run = run_id, validation = NULL) {
  files <- purrr::map(input_files, input_path, run = run)
  hashes <- purrr::map_chr(files, ~ digest::digest(file = .x, algo = "sha256"))

  canonical_run <- validation$run_id
  if (is.null(canonical_run)) canonical_run <- run

  payload <- list(
    schema_version = analysis_schema_version,
    run_id = canonical_run,
    run_dir = run,
    generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    inputs = purrr::imap(files, function(path, name) {
      list(
        path = as.character(path),
        sha256 = hashes[[name]]
      )
    }),
    validation = validation
  )

  dest <- out_path("input_manifest.json", subdir = "logs", run = run)
  fs::dir_create(fs::path_dir(dest))
  jsonlite::write_json(payload, dest, pretty = TRUE, auto_unbox = TRUE)

  invisible(dest)
}

read_analysis_run <- function(run = run_id) {
  assert_inputs(run = run)
  paths <- purrr::map(input_files, input_path, run = run)

  predictions <- readr::read_csv(
    paths$predictions,
    col_types = prediction_col_types,
    show_col_types = FALSE,
    progress = FALSE
  )

  claims <- readr::read_csv(
    paths$claims,
    col_types = claims_col_types,
    show_col_types = FALSE,
    progress = FALSE
  )

  clusters <- readr::read_csv(
    paths$clusters,
    col_types = clusters_col_types,
    show_col_types = FALSE,
    progress = FALSE
  )

  manifest <- jsonlite::read_json(paths$manifest, simplifyVector = TRUE)

  validation <- validate_analysis_run(
    predictions = predictions,
    claims = claims,
    clusters = clusters,
    manifest = manifest,
    run = run
  )

  claims$claim_date_parsed <- as.Date(claims$claim_date, format = "%d-%m-%Y")
  if (anyNA(claims$claim_date_parsed)) {
    warning("Hay fechas de claim no parseables; revisa claim_date_parsed.", call. = FALSE)
  }

  input_manifest <- write_input_manifest(run = run, validation = validation)

  list(
    run = run,
    predictions = predictions,
    claims = claims,
    clusters = clusters,
    manifest = manifest,
    validation = validation,
    input_manifest = input_manifest
  )
}

## Carga del run activo ---------------------------------------------------

run_data <- read_analysis_run(run_id)

predictions <- run_data$predictions
claims <- run_data$claims
clusters <- run_data$clusters
analysis_manifest <- run_data$manifest
analysis_validation <- run_data$validation
input_manifest <- run_data$input_manifest

message(sprintf(
  "Cargado run '%s': %d predicciones, %d claims, %d clusters, %d condiciones, %d modelos.",
  run_id,
  nrow(predictions),
  nrow(claims),
  nrow(clusters),
  length(unique(predictions$condition_key)),
  length(unique(predictions$model_id))
))
