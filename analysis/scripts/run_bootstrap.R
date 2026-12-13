here::i_am("analysis.Rproj")

source(here::here("R", "paths.R"))
source(here::here("R", "00_setup.R"))
source(here::here("R", "metrics.R"))

init_output_dirs()

source(here::here("R", "01_load_data.R"))
source(here::here("R", "03_bootstrap.R"))

B <- as.integer(Sys.getenv("TFM_BOOTSTRAP_B", unset = "5000"))
unit <- Sys.getenv("TFM_BOOTSTRAP_UNIT", unset = "cluster")

run_bootstrap(B = B, unit = unit)
