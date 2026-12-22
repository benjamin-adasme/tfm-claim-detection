here::i_am("analysis.Rproj")

source(here::here("R", "paths.R"))
source(here::here("R", "00_setup.R"))

init_output_dirs()

source(here::here("R", "08_calibration.R"))
