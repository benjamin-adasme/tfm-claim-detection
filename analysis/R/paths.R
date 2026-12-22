analysis_root <- fs::path_abs(here::here())
repo_root     <- fs::path_dir(analysis_root)

run_id <- Sys.getenv("TFM_RUN_ID", unset = "full")
if (!grepl("^[A-Za-z0-9._-]+$", run_id)) {
  stop("TFM_RUN_ID no válido: ", run_id, call. = FALSE)
}
# results/ puede estar fuera del repo sin tocar el código
results_root <- fs::path_abs(Sys.getenv(
  "TFM_RESULTS_ROOT",
  unset = fs::path(repo_root, "results")
))

configs_dir    <- fs::path(repo_root, "configs")
project_config <- fs::path(configs_dir, "project.yaml")

## Entradas: results/<run>/analysis/ ------------------------------------

input_dir <- function(run = run_id) {
  fs::path(results_root, run, "analysis")
}

input_path <- function(file, run = run_id) {
  fs::path(input_dir(run), file)
}

input_files <- c(
  predictions = "predictions.csv",
  claims      = "claims.csv",
  clusters    = "clusters.csv",
  manifest    = "analysis_manifest.json"
)

## Entradas: results/calibration/tables/ (temperature scaling) -----------

calibration_input_dir <- fs::path(results_root, "calibration", "tables")

calibration_input_path <- function(file) {
  fs::path(calibration_input_dir, file)
}


## Salidas: analysis/outputs/<run>/ -------------------------------------

output_dir <- function(run = run_id) {
  fs::path(analysis_root, "outputs", run)
}

output_subdirs <- c("tables", "figures", "models", "cache", "logs")

out_path <- function(..., subdir = output_subdirs, run = run_id) {
  subdir <- match.arg(subdir)
  fs::path(output_dir(run), subdir, ...)
}

init_output_dirs <- function(run = run_id) {
  dirs <- fs::path(output_dir(run), output_subdirs)
  fs::dir_create(c(output_dir(run), dirs))
  invisible(dirs)
}

## Validación de entradas -----------------------------------------------

assert_inputs <- function(run = run_id, files = input_files) {
  paths <- fs::path(input_dir(run), files)
  missing <- files[!fs::file_exists(paths)]

  if (length(missing) > 0) {
    stop(
      "Faltan entradas para el run '", run, "':\n",
      paste0("  - ", missing, collapse = "\n"),
      "\n\nGenera las tablas con:\n",
      "  uv run tfm-claim-detection export \\\n",
      "    --results results/", run, "/experiments_results.jsonl \\\n",
      "    --out-dir results/", run, "/analysis",
      call. = FALSE
    )
  }

  invisible(TRUE)
}
