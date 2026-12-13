## Paquetes del proyecto

suppressPackageStartupMessages({
  library(conflicted)
  library(here)
  library(fs)
  library(readr)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(stringr)
  library(janitor)
  library(ggplot2)
  library(scales)
  library(patchwork)
  library(ggdist)
})

## Conflictos -----------------------------------------------------------

conflicted::conflict_prefer("filter", "dplyr")
conflicted::conflict_prefer("lag",    "dplyr")
conflicted::conflict_prefer("slice",  "dplyr")

## Configuración del proyecto -------------------------------------------

if (!fs::file_exists(project_config)) {
  stop("No existe el archivo de configuración: ", project_config, call. = FALSE)
}

project_cfg <- yaml::read_yaml(project_config)

seed <- project_cfg$project$random_seed
if (is.null(seed)) seed <- 42L

label_levels <- c("A", "B", "C", "D")
label_names  <- stats::setNames(
  unlist(project_cfg$labels, use.names = FALSE),
  label_levels
)

stopifnot(length(label_names) == length(label_levels))
stopifnot(!anyDuplicated(label_names))

## Semilla --------------------------------------------------------------

set.seed(as.integer(seed))

## Opciones globales ----------------------------------------------------

options(
  stringsAsFactors       = FALSE,
  dplyr.summarise.inform = FALSE,
  scipen                 = 999,
  width                  = 120
)

Sys.setenv(TZ = "UTC")
invisible(Sys.setlocale("LC_TIME", "C"))

## Tema -----------------------------------------------------------------

theme_tfm <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      panel.grid.minor     = element_blank(),
      panel.grid.major.x   = element_blank(),
      legend.position      = "bottom",
      plot.title.position  = "plot",
      plot.caption.position = "plot"
    )
}

theme_set(theme_tfm())

## Paletas --------------------------------------------------------------

label_palette <- c(
  A = "#0072B2",
  B = "#D55E00",
  C = "#009E73",
  D = "#CC79A7"
)

evidence_palette <- c(
  E0 = "#1B9E77",
  E1 = "#D95F02",
  E2 = "#7570B3",
  E3 = "#E7298A",
  E4 = "#66A61E"
)

## Contexto -------------------------------------------------------------

message(
  "Run: ", run_id,
  " | entradas: ", input_dir(),
  " | salidas: ",  output_dir()
)
