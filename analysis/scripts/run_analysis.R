here::i_am("analysis.Rproj")

source(here::here("R", "paths.R"))
source(here::here("R", "00_setup.R"))
source(here::here("R", "metrics.R"))
source(here::here("R", "calibration.R"))
source(here::here("R", "contrasts.R"))

init_output_dirs()

source(here::here("R", "01_load_data.R"))
source(here::here("R", "02_descriptives.R"))
source(here::here("R", "03_bootstrap.R"))

source(here::here("R", "04_mixed_models.R"))
source(here::here("R", "05_robustness.R"))
source(here::here("R", "06_figures.R"))
source(here::here("R", "08_calibration.R"))
source(here::here("R", "07_tables.R"))

message("Pipeline completo: ", run_id)
