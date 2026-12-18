#!/usr/bin/env Rscript

# =============================================================================
# run_PSV15_multiGGM.R
# =============================================================================
#
# Native Bayesian multiple-GGM benchmark for Experiment A.
#
# Method:
#   Peterson, Stingo & Vannucci (2015), Bayesian inference of multiple
#   Gaussian graphical models, via the R package `multiGGM`.
#
# Important design choices:
#   * The proposed ConeMALA method is NOT refit here.
#   * PSV15 is fit only to the exact Experiment A training observations.
#   * Data-generating truth and held-out test observations are used only for evaluation.
#   * The G-Wishart method is used: method = "gwishart".
#   * The package C++ engine is used: engine = "cpp".
#   * Because Experiment A uses a known zero-mean Gaussian working model,
#     the fit is supplied with S_k = X_k' X_k and n_k rather than re-centering
#     the training observations.
#   * K = 2 contexts and p = 15 scalar variables.
#   * PSV15 remains an unrestricted scalar-variable multiple GGM. It is NOT
#     forced onto the six-edge matrix-valued scaffold.
#
# Repository placement:
#
#   experiments/controlled_change/run_PSV15_multiGGM.R
#
# Example:
#
#   Rscript experiments/controlled_change/run_PSV15_multiGGM.R --profile smoke
#   Rscript experiments/controlled_change/run_PSV15_multiGGM.R --profile pilot
#   Rscript experiments/controlled_change/run_PSV15_multiGGM.R --profile paper
#
# Optional:
#
#   --repo-root /path/to/repository
#   --save-fits
#
# Before running:
#
#   install.packages("R.matlab")
#   remotes::install_github("mljaniczek/multiGGMr")
#
# The GitHub repository installs the package with the library name `multiGGM`.
# =============================================================================


# -----------------------------------------------------------------------------
# Configuration / CLI
# -----------------------------------------------------------------------------

full_args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", full_args, value = TRUE)
if (length(file_arg) > 0L) {
  script_path <- normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE)
  DEFAULT_REPO <- normalizePath(
    file.path(dirname(script_path), "..", ".."),
    mustWork = TRUE
  )
} else {
  DEFAULT_REPO <- normalizePath(getwd(), mustWork = TRUE)
}

args <- commandArgs(trailingOnly = TRUE)

get_arg <- function(flag, default = NULL) {
  hit <- which(args == flag)
  if (length(hit) == 0L) return(default)
  if (hit[1] == length(args)) {
    stop(sprintf("Missing value after %s", flag))
  }
  args[hit[1] + 1L]
}

has_flag <- function(flag) any(args == flag)

PROFILE <- get_arg("--profile", "smoke")
REPO <- normalizePath(
  get_arg("--repo-root", DEFAULT_REPO),
  mustWork = TRUE
)
SAVE_FITS <- has_flag("--save-fits")

if (!(PROFILE %in% c("smoke", "pilot", "paper"))) {
  stop("--profile must be one of: smoke, pilot, paper")
}

# The paper export contains all 120 cases, so it is the canonical PSV15 input.
INPUT_DIR <- file.path(
  REPO,
  "results",
  "experiment_A",
  "native_competitor_comparison",
  "paper",
  "PSV15_inputs"
)

OUTPUT_DIR <- file.path(
  REPO,
  "results",
  "experiment_A",
  "native_competitor_comparison",
  PROFILE,
  "PSV15_multiGGM"
)

dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(OUTPUT_DIR, "cases"), recursive = TRUE, showWarnings = FALSE)

# MCMC budgets.
#
# smoke:
#   one case; simply verifies the complete pipeline.
#
# pilot:
#   D*=1 over 5 seeds x 3 n x 2 families = 30 cases.
#
# paper:
#   all 120 cases with four chains.
#
if (PROFILE == "smoke") {
  BURNIN <- 500L
  NSAVE <- 200L
  THIN <- 1L
  NCHAINS <- 1L
} else if (PROFILE == "pilot") {
  BURNIN <- 2000L
  NSAVE <- 1000L
  THIN <- 1L
  NCHAINS <- 2L
} else {
  BURNIN <- 5000L
  NSAVE <- 2000L
  THIN <- 1L
  NCHAINS <- 4L
}

NCORES <- max(1L, min(NCHAINS, parallel::detectCores() - 1L))
USE_PARALLEL <- NCHAINS > 1L

# Experiment A structure.
M <- 5L
D <- 3L
P <- M * D


# -----------------------------------------------------------------------------
# Package checks
# -----------------------------------------------------------------------------

required <- c("multiGGM", "R.matlab")

missing <- required[
  !vapply(required, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing) > 0L) {
  stop(
    paste0(
      "Missing R package(s): ",
      paste(missing, collapse = ", "),
      "\nInstall R.matlab with install.packages(\"R.matlab\"). ",
      "Install multiGGM with ",
      "remotes::install_github(\"mljaniczek/multiGGMr\")."
    )
  )
}

suppressPackageStartupMessages(library(multiGGM))


# -----------------------------------------------------------------------------
# Numerical helpers
# -----------------------------------------------------------------------------

sym <- function(A) 0.5 * (A + t(A))

relative_fro <- function(Ahat, Atrue) {
  num <- sqrt(sum((Ahat - Atrue)^2))
  den <- max(sqrt(sum(Atrue^2)), 1e-14)
  num / den
}

gaussian_nll_precision <- function(X, Q) {
  Q <- sym(Q)
  ld <- as.numeric(determinant(Q, logarithm = TRUE)$modulus)

  if (!is.finite(ld)) {
    stop("Non-finite precision log determinant.")
  }

  quad <- rowSums((X %*% Q) * X)

  0.5 * (
    ncol(X) * log(2 * pi) -
      ld +
      mean(quad)
  )
}

module_pairs <- function(m = M) {
  ans <- list()
  k <- 1L
  for (i in seq_len(m - 1L)) {
    for (j in (i + 1L):m) {
      ans[[k]] <- c(i, j)
      k <- k + 1L
    }
  }
  ans
}

block_of <- function(A, pair, d = D) {
  i <- pair[1]
  j <- pair[2]

  rows <- ((i - 1L) * d + 1L):(i * d)
  cols <- ((j - 1L) * d + 1L):(j * d)

  A[rows, cols, drop = FALSE]
}

block_change_scores <- function(Q0, Q1, pairs = module_pairs()) {
  delta <- Q1 - Q0
  vapply(
    pairs,
    function(pair) sqrt(sum(block_of(delta, pair)^2)),
    numeric(1)
  )
}

block_pip_scores <- function(PIP, pairs = module_pairs(), summary = "mean") {
  vapply(
    pairs,
    function(pair) {
      B <- block_of(PIP, pair)

      if (summary == "mean") {
        mean(B)
      } else if (summary == "max") {
        max(B)
      } else {
        stop("Unknown PIP block summary.")
      }
    },
    numeric(1)
  )
}

localization_metrics <- function(scores, changed_index) {
  positive <- as.integer(changed_index)
  spos <- scores[positive]
  negatives <- scores[-positive]

  tol <- 1e-12 * max(1, abs(spos), max(abs(scores)))

  n_higher <- sum(negatives > spos + tol)
  n_lower <- sum(negatives < spos - tol)
  n_equal <- length(negatives) - n_higher - n_lower

  # Average tied rank, with rank 1 = largest score.
  rank_average_ties <- 1 + n_higher + 0.5 * n_equal

  # One-positive AUROC with half credit for ties.
  auroc <- (n_lower + 0.5 * n_equal) / length(negatives)

  # With one positive, average precision is precision at the threshold where
  # the positive first enters. All tied negatives enter at the same threshold.
  # With one positive pair this equals average precision (AP).
  # The legacy output column name `auprc` is retained for compatibility.
  auprc <- 1 / (1 + n_higher + n_equal)

  c(
    rank_average_ties = rank_average_ties,
    auroc = auroc,
    auprc = auprc
  )
}

pair_index <- function(pair, pairs = module_pairs()) {
  pair <- sort(as.integer(pair))
  hits <- which(
    vapply(
      pairs,
      function(x) identical(as.integer(x), pair),
      logical(1)
    )
  )

  if (length(hits) != 1L) {
    stop(
      sprintf(
        "Could not uniquely identify changed module pair (%d,%d).",
        pair[1],
        pair[2]
      )
    )
  }

  hits
}


# -----------------------------------------------------------------------------
# MATLAB input normalization
# -----------------------------------------------------------------------------

mat_get <- function(mat, name) {

  candidates <- unique(c(
    name,
    chartr("_", ".", name)
  ))

  hit <- candidates[candidates %in% names(mat)]

  if (length(hit) == 0L) {
    stop(
      sprintf(
        paste0(
          "Variable '%s' not found in .mat file.\n",
          "Available variables:\n%s"
        ),
        name,
        paste(names(mat), collapse = ", ")
      )
    )
  }

  mat[[hit[1L]]]
}

as_numeric_matrix <- function(x) {
  x <- as.matrix(x)
  storage.mode(x) <- "double"
  x
}

coerce_observation_matrix <- function(X, p = P) {
  X <- as_numeric_matrix(X)

  if (ncol(X) == p) {
    return(X)
  }

  if (nrow(X) == p) {
    warning("Transposing observation matrix loaded from .mat.")
    return(t(X))
  }

  stop(
    sprintf(
      "Observation matrix has shape %d x %d; expected n x %d.",
      nrow(X), ncol(X), p
    )
  )
}

coerce_square <- function(A, p = P) {
  A <- as_numeric_matrix(A)

  if (!identical(dim(A), c(p, p))) {
    stop(
      sprintf(
        "Expected %d x %d matrix, got %d x %d.",
        p, p, nrow(A), ncol(A)
      )
    )
  }

  sym(A)
}


# -----------------------------------------------------------------------------
# multiGGM post-processing normalization
# -----------------------------------------------------------------------------

normalize_group_matrices <- function(x, K = 2L, p = P, label = "object") {
  # Most natural return type: list of K p x p matrices.
  if (is.list(x) && length(x) == K) {
    ok <- vapply(
      x,
      function(z) is.matrix(z) && identical(dim(z), c(p, p)),
      logical(1)
    )
    if (all(ok)) {
      return(lapply(x, sym))
    }
  }

  dx <- dim(x)

  # p x p x K array
  if (!is.null(dx) && length(dx) == 3L &&
      identical(as.integer(dx), c(p, p, K))) {
    return(lapply(seq_len(K), function(k) sym(x[, , k])))
  }

  # K x p x p array
  if (!is.null(dx) && length(dx) == 3L &&
      identical(as.integer(dx), c(K, p, p))) {
    return(lapply(seq_len(K), function(k) sym(x[k, , ])))
  }

  details <- paste(capture.output(str(x)), collapse = "\n")

  stop(
    sprintf(
      "Could not normalize %s into %d precision matrices.\n%s",
      label, K, details
    )
  )
}

normalize_diff_pip <- function(x, p = P) {
  if (is.matrix(x) && identical(dim(x), c(p, p))) {
    return(sym(x))
  }

  dx <- dim(x)

  if (!is.null(dx) && length(dx) == 3L &&
      dx[1] == p && dx[2] == p && dx[3] == 1L) {
    return(sym(x[, , 1L]))
  }

  if (is.list(x)) {
    candidate <- Filter(
      function(z) is.matrix(z) && identical(dim(z), c(p, p)),
      x
    )
    if (length(candidate) == 1L) {
      return(sym(candidate[[1L]]))
    }
  }

  details <- paste(capture.output(str(x)), collapse = "\n")

  stop(
    paste0(
      "Could not normalize pip_diff_edge() output into a p x p matrix.\n",
      details
    )
  )
}

average_matrices <- function(mats) {
  Reduce(`+`, mats) / length(mats)
}

max_pairwise_rel_disagreement <- function(mats) {
  if (length(mats) < 2L) return(NA_real_)

  vals <- c()

  for (i in seq_len(length(mats) - 1L)) {
    for (j in (i + 1L):length(mats)) {
      denom <- max(
        0.5 * (
          sqrt(sum(mats[[i]]^2)) +
            sqrt(sum(mats[[j]]^2))
        ),
        1e-14
      )
      vals <- c(
        vals,
        sqrt(sum((mats[[i]] - mats[[j]])^2)) / denom
      )
    }
  }

  max(vals)
}


# -----------------------------------------------------------------------------
# Stable case seed
# -----------------------------------------------------------------------------

case_seed <- function(seed, n, effect, family) {
  family_code <- if (family == "sparse") 17L else 29L

  raw <- (
    as.double(seed) * 1000003 +
      as.double(n) * 1009 +
      round(as.double(effect) * 100) * 917 +
      family_code * 7919
  )

  as.integer(raw %% (.Machine$integer.max - 1L)) + 1L
}


# -----------------------------------------------------------------------------
# Read manifest and select profile
# -----------------------------------------------------------------------------

manifest_path <- file.path(INPUT_DIR, "manifest.csv")

if (!file.exists(manifest_path)) {
  stop(
    paste0(
      "PSV15 input manifest not found:\n",
      manifest_path,
      "\nRun the paper-profile Python native-competitor export first."
    )
  )
}

manifest <- read.csv(manifest_path, stringsAsFactors = FALSE)

needed_cols <- c("family", "effect", "seed", "n", "file")
missing_cols <- setdiff(needed_cols, names(manifest))

if (length(missing_cols) > 0L) {
  stop(
    paste(
      "Manifest missing columns:",
      paste(missing_cols, collapse = ", ")
    )
  )
}

if (PROFILE == "smoke") {
  manifest <- subset(
    manifest,
    family == "sparse" &
      abs(effect - 1.0) < 1e-12 &
      seed == 11 &
      n == 200
  )
} else if (PROFILE == "pilot") {
  manifest <- subset(
    manifest,
    abs(effect - 1.0) < 1e-12
  )
}

manifest <- manifest[
  order(
    manifest$family,
    manifest$effect,
    manifest$seed,
    manifest$n
  ),
  ,
  drop = FALSE
]

if (nrow(manifest) == 0L) {
  stop("No cases remain after profile filtering.")
}


# -----------------------------------------------------------------------------
# Run one case
# -----------------------------------------------------------------------------

run_one_case <- function(row) {
  family <- as.character(row$family)
  effect <- as.numeric(row$effect)
  seed <- as.integer(row$seed)
  n_obs <- as.integer(row$n)

  effect_tag <- gsub("\\.", "p", sprintf("%.2f", effect))

  case_id <- sprintf(
    "%s_D%s_seed%d_n%d",
    family,
    effect_tag,
    seed,
    n_obs
  )

  case_dir <- file.path(OUTPUT_DIR, "cases", case_id)
  dir.create(case_dir, recursive = TRUE, showWarnings = FALSE)

  metric_file <- file.path(case_dir, "metrics.rds")

  # Resume support.
  if (file.exists(metric_file)) {
    message("RESUME: ", case_id)
    return(readRDS(metric_file))
  }

  message("RUN: ", case_id)

  mat_path <- as.character(row$file)

  # If the manifest contains an old absolute path, fall back to the file name
  # inside the canonical INPUT_DIR.
  if (!file.exists(mat_path)) {
    mat_path <- file.path(INPUT_DIR, basename(mat_path))
  }

  if (!file.exists(mat_path)) {
    stop("Input .mat file not found: ", mat_path)
  }

  mat <- R.matlab::readMat(mat_path)

  X0_train <- coerce_observation_matrix(
    mat_get(mat, "X0_train")
  )
  X1_train <- coerce_observation_matrix(
    mat_get(mat, "X1_train")
  )
  X0_test <- coerce_observation_matrix(
    mat_get(mat, "X0_test")
  )
  X1_test <- coerce_observation_matrix(
    mat_get(mat, "X1_test")
  )

  Q0_true <- coerce_square(
    mat_get(mat, "Q0_true")
  )
  Q1_true <- coerce_square(
    mat_get(mat, "Q1_true")
  )

  if (nrow(X0_train) != n_obs || nrow(X1_train) != n_obs) {
    stop(
      sprintf(
        "%s: training sample-size mismatch. Manifest n=%d, data=(%d,%d).",
        case_id,
        n_obs,
        nrow(X0_train),
        nrow(X1_train)
      )
    )
  }

  # Changed module pair from the exact Experiment A scaffold export.
  edges0 <- as.matrix(mat_get(mat, "edges_zero_based"))
  storage.mode(edges0) <- "integer"

  if (ncol(edges0) != 2L && nrow(edges0) == 2L) {
    edges0 <- t(edges0)
  }

  edge_index <- as.integer(
    mat_get(mat, "changed_edge_index_one_based")[1]
  )

  changed_pair <- as.integer(edges0[edge_index, ]) + 1L
  changed_pair <- sort(changed_pair)
  changed_pair_index <- pair_index(changed_pair)

  # Preserve the exact zero-mean Experiment A likelihood convention.
  S_list <- list(
    crossprod(X0_train),
    crossprod(X1_train)
  )
  n_vec <- c(nrow(X0_train), nrow(X1_train))

  this_seed <- case_seed(seed, n_obs, effect, family)

  started <- Sys.time()

  fit <- multiGGM::multiggm_mcmc(
    S_list = S_list,
    n_vec = n_vec,
    burnin = BURNIN,
    nsave = NSAVE,
    thin = THIN,
    nchains = NCHAINS,
    parallel = USE_PARALLEL,
    ncores = NCORES,
    seed = this_seed,
    method = "gwishart",
    hyper = NULL,
    engine = "cpp"
  )

  runtime_sec <- as.numeric(
    difftime(Sys.time(), started, units = "secs")
  )

  # Save package-native summary text for audit.
  summary_text <- capture.output(summary(fit))
  writeLines(
    summary_text,
    file.path(case_dir, "fit_summary.txt")
  )

  # Extract chain-specific posterior summaries and pool equally across chains.
  Q0_chain <- vector("list", NCHAINS)
  Q1_chain <- vector("list", NCHAINS)
  PIP_chain <- vector("list", NCHAINS)

  for (cc in seq_len(NCHAINS)) {
    qcc <- normalize_group_matrices(
      multiGGM::posterior_precision(fit, chain = cc),
      K = 2L,
      p = P,
      label = sprintf("posterior_precision(chain=%d)", cc)
    )

    Q0_chain[[cc]] <- qcc[[1L]]
    Q1_chain[[cc]] <- qcc[[2L]]

    PIP_chain[[cc]] <- normalize_diff_pip(
      multiGGM::pip_diff_edge(fit, chain = cc),
      p = P
    )
  }

  Q0_hat <- average_matrices(Q0_chain)
  Q1_hat <- average_matrices(Q1_chain)
  PIP_diff <- average_matrices(PIP_chain)

  # Save compact posterior summaries even when full fits are not retained.
  saveRDS(
    list(
      Q0_hat = Q0_hat,
      Q1_hat = Q1_hat,
      PIP_diff = PIP_diff,
      Q0_chain = Q0_chain,
      Q1_chain = Q1_chain,
      PIP_chain = PIP_chain,
      changed_pair = changed_pair,
      case_seed = this_seed
    ),
    file.path(case_dir, "posterior_summary.rds")
  )

  if (SAVE_FITS) {
    saveRDS(
      fit,
      file.path(case_dir, "fit.rds"),
      compress = FALSE
    )
  }

  # Global precision metrics.
  global <- data.frame(
    family = family,
    effect = effect,
    seed = seed,
    n = n_obs,
    method = "PSV15_multiGGM_gwishart",
    q0_rel_fro = relative_fro(Q0_hat, Q0_true),
    q1_rel_fro = relative_fro(Q1_hat, Q1_true),
    delta_q_rel_fro = relative_fro(
      Q1_hat - Q0_hat,
      Q1_true - Q0_true
    ),
    test_nll0 = gaussian_nll_precision(X0_test, Q0_hat),
    test_nll1 = gaussian_nll_precision(X1_test, Q1_hat),
    test_nll_mean = 0.5 * (
      gaussian_nll_precision(X0_test, Q0_hat) +
        gaussian_nll_precision(X1_test, Q1_hat)
    ),
    runtime_sec = runtime_sec,
    stringsAsFactors = FALSE
  )

  # Native unrestricted localization over all ten module pairs.
  pairs <- module_pairs()

  delta_scores <- block_change_scores(
    Q0_hat,
    Q1_hat,
    pairs
  )

  pip_mean_scores <- block_pip_scores(
    PIP_diff,
    pairs,
    summary = "mean"
  )

  pip_max_scores <- block_pip_scores(
    PIP_diff,
    pairs,
    summary = "max"
  )

  make_loc_row <- function(score_type, scores) {
    metrics <- localization_metrics(
      scores,
      changed_pair_index
    )

    data.frame(
      family = family,
      effect = effect,
      seed = seed,
      n = n_obs,
      method = "PSV15_multiGGM_gwishart",
      scope = "all_10_node_pairs",
      score_type = score_type,
      changed_module_i = changed_pair[1],
      changed_module_j = changed_pair[2],
      rank_average_ties = unname(
        metrics["rank_average_ties"]
      ),
      auroc = unname(metrics["auroc"]),
      auprc = unname(metrics["auprc"]),
      changed_score = scores[changed_pair_index],
      stringsAsFactors = FALSE
    )
  }

  localization <- rbind(
    make_loc_row(
      "posterior_mean_deltaQ_block_fro",
      delta_scores
    ),
    make_loc_row(
      "mean_scalar_differential_edge_PIP_in_block",
      pip_mean_scores
    ),
    make_loc_row(
      "max_scalar_differential_edge_PIP_in_block",
      pip_max_scores
    )
  )

  # Chain-mean agreement diagnostic.
  diagnostic <- data.frame(
    family = family,
    effect = effect,
    seed = seed,
    n = n_obs,
    nchains = NCHAINS,
    burnin = BURNIN,
    nsave = NSAVE,
    thin = THIN,
    max_pairwise_chainmean_rel_Q0 =
      max_pairwise_rel_disagreement(Q0_chain),
    max_pairwise_chainmean_rel_Q1 =
      max_pairwise_rel_disagreement(Q1_chain),
    runtime_sec = runtime_sec,
    stringsAsFactors = FALSE
  )

  result <- list(
    global = global,
    localization = localization,
    diagnostic = diagnostic
  )

  saveRDS(result, metric_file)

  result
}


# -----------------------------------------------------------------------------
# Run / resume all selected cases
# -----------------------------------------------------------------------------

cat("\nPSV15 / multiGGM benchmark\n")
cat("==========================\n")
cat("profile   :", PROFILE, "\n")
cat("cases     :", nrow(manifest), "\n")
cat("burnin    :", BURNIN, "\n")
cat("nsave     :", NSAVE, "\n")
cat("thin      :", THIN, "\n")
cat("nchains   :", NCHAINS, "\n")
cat("parallel  :", USE_PARALLEL, "\n")
cat("ncores    :", NCORES, "\n")
cat("save fits :", SAVE_FITS, "\n")
cat("input     :", INPUT_DIR, "\n")
cat("output    :", OUTPUT_DIR, "\n\n")

all_results <- vector("list", nrow(manifest))

for (rr in seq_len(nrow(manifest))) {
  all_results[[rr]] <- run_one_case(
    manifest[rr, , drop = FALSE]
  )

  cat(
    sprintf(
      "Completed %d/%d\n",
      rr,
      nrow(manifest)
    )
  )
}

GLOBAL <- do.call(
  rbind,
  lapply(all_results, `[[`, "global")
)

LOCALIZATION <- do.call(
  rbind,
  lapply(all_results, `[[`, "localization")
)

DIAGNOSTICS <- do.call(
  rbind,
  lapply(all_results, `[[`, "diagnostic")
)

write.csv(
  GLOBAL,
  file.path(OUTPUT_DIR, "global_precision_PSV15.csv"),
  row.names = FALSE
)

write.csv(
  LOCALIZATION,
  file.path(OUTPUT_DIR, "localization_PSV15.csv"),
  row.names = FALSE
)

write.csv(
  DIAGNOSTICS,
  file.path(OUTPUT_DIR, "mcmc_chainmean_diagnostics_PSV15.csv"),
  row.names = FALSE
)


# -----------------------------------------------------------------------------
# Base-R summaries
# -----------------------------------------------------------------------------

summarize_metrics <- function(df, group_cols, metric_cols) {
  keys <- unique(df[group_cols])

  rows <- vector("list", nrow(keys))

  for (ii in seq_len(nrow(keys))) {
    keep <- rep(TRUE, nrow(df))

    for (cc in group_cols) {
      keep <- keep & (df[[cc]] == keys[[cc]][ii])
    }

    g <- df[keep, , drop = FALSE]

    out <- as.list(keys[ii, , drop = FALSE])
    out$n_replicates <- nrow(g)

    for (metric in metric_cols) {
      vals <- as.numeric(g[[metric]])
      out[[paste0(metric, "_mean")]] <- mean(vals, na.rm = TRUE)
      out[[paste0(metric, "_sd")]] <- if (sum(is.finite(vals)) > 1L) {
        sd(vals, na.rm = TRUE)
      } else {
        NA_real_
      }
    }

    rows[[ii]] <- as.data.frame(
      out,
      stringsAsFactors = FALSE
    )
  }

  do.call(rbind, rows)
}

SUMMARY_GLOBAL <- summarize_metrics(
  GLOBAL,
  c("family", "effect", "n", "method"),
  c(
    "q0_rel_fro",
    "q1_rel_fro",
    "delta_q_rel_fro",
    "test_nll_mean",
    "runtime_sec"
  )
)

SUMMARY_LOCALIZATION <- summarize_metrics(
  LOCALIZATION,
  c(
    "family",
    "effect",
    "n",
    "method",
    "scope",
    "score_type"
  ),
  c(
    "rank_average_ties",
    "auroc",
    "auprc",
    "changed_score"
  )
)

SUMMARY_DIAGNOSTICS <- summarize_metrics(
  DIAGNOSTICS,
  c("family", "effect", "n"),
  c(
    "max_pairwise_chainmean_rel_Q0",
    "max_pairwise_chainmean_rel_Q1",
    "runtime_sec"
  )
)

write.csv(
  SUMMARY_GLOBAL,
  file.path(OUTPUT_DIR, "SUMMARY_PSV15_global.csv"),
  row.names = FALSE
)

write.csv(
  SUMMARY_LOCALIZATION,
  file.path(OUTPUT_DIR, "SUMMARY_PSV15_localization.csv"),
  row.names = FALSE
)

write.csv(
  SUMMARY_DIAGNOSTICS,
  file.path(OUTPUT_DIR, "SUMMARY_PSV15_diagnostics.csv"),
  row.names = FALSE
)


# -----------------------------------------------------------------------------
# Run configuration
# -----------------------------------------------------------------------------

config <- data.frame(
  field = c(
    "profile",
    "method",
    "engine",
    "zero_mean_scatter_input",
    "burnin",
    "nsave",
    "thin",
    "nchains",
    "parallel",
    "ncores",
    "n_cases",
    "truth_used_for_fitting",
    "test_used_for_fitting",
    "save_full_fits"
  ),
  value = c(
    PROFILE,
    "gwishart",
    "cpp",
    "TRUE",
    BURNIN,
    NSAVE,
    THIN,
    NCHAINS,
    USE_PARALLEL,
    NCORES,
    nrow(manifest),
    "FALSE",
    "FALSE",
    SAVE_FITS
  ),
  stringsAsFactors = FALSE
)

write.csv(
  config,
  file.path(OUTPUT_DIR, "PSV15_run_config.csv"),
  row.names = FALSE
)

cat("\nFinished PSV15 / multiGGM benchmark.\n")
cat("Results written to:\n", OUTPUT_DIR, "\n")
