commit <- "d730afde0ea1ea52f6f48c51dfcd16ddd306ecc8"
if (.Platform$OS.type == "windows") Sys.setlocale("LC_CTYPE", "English_United States.utf8")
.libPaths(c("r_lib", .libPaths()))
suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(dplyr))
upstream <- file.path(Sys.getenv("PLANTCELLCHAT_UPSTREAM", unset = paste0("PlantCellChat-", commit)), "R")
source_files <- c("CreatePlantCellChat.R", "SetPccIdent.R", "CalculateCommunStrength.R",
                  "CalculateSpatialCommunStrength.R", "ExtractSignalingData.R",
                  "IdentifyOverexpressedGenes.R", "ExtractOverExpressedInteractions.R")
for (filename in source_files) source(file.path(upstream, filename))

create_object <- function(expression, metadata, candidates) {
  positions <- as.matrix(metadata[c("x", "y")])
  stopifnot(identical(rownames(metadata), colnames(expression)), !anyDuplicated(positions),
            all(c(candidates$ligand, candidates$receptor) %in% rownames(expression)))
  object <- CreatePlantCellChat(object = expression, meta = metadata, input.ident = "domain",
                                spatial.coord = positions)
  relevant_genes <- sort(unique(c(candidates$ligand, candidates$receptor)))
  interactions <- data.frame(
    Interaction_name = candidates$candidate_key,
    Interaction_type = "Interacting protein",
    Ligand = candidates$ligand,
    Receptor = candidates$receptor,
    Complex1 = NA_character_, Complex2 = NA_character_,
    CoAreceptor = NA_character_, CoIreceptor = NA_character_,
    Agonist = NA_character_, Antagonist = NA_character_, Signal = "Not specified",
    row.names = candidates$candidate_key
  )
  object@database$interaction <- interactions
  object@database$genelist <- data.frame(Gene_ID = relevant_genes)
  ExtractSignalingData(object)
}

native_spatial <- function(object) {
  if (nrow(object@lrpairs$lr.signaling) == 0L) return(NULL)
  result <- CalculateSpatialCommunStrength(object, Kh = 0.5, n = 1, k.neighbors = 5, n.distance = 10)
  probability <- result@spatial$sp.net$prob
  stopifnot(identical(dimnames(probability)[[1]], colnames(object@data.signaling)),
            identical(dimnames(probability)[[2]], colnames(object@data.signaling)),
            identical(dimnames(probability)[[3]], rownames(object@lrpairs$lr.signaling)),
            all(is.finite(probability)), all(probability >= 0))
  probability
}

summarize_tensor <- function(probability, candidates, neighbors) {
  findings <- data.frame(candidate_key = candidates$candidate_key, retained = FALSE,
                         all_distinct_mean = NA_real_, native_k5_mean = NA_real_)
  if (!is.null(probability)) {
    distinct <- row(probability[, , 1]) != col(probability[, , 1])
    for (index in seq_along(dimnames(probability)[[3]])) {
      key <- dimnames(probability)[[3]][index]
      positions <- probability[, , index]
      location <- match(key, findings$candidate_key)
      findings[location, "retained"] <- TRUE
      findings[location, "all_distinct_mean"] <- mean(positions[distinct])
      findings[location, "native_k5_mean"] <- mean(positions[neighbors])
    }
  }
  findings
}

smoke_test <- function() {
  names <- paste0("spot_", seq_len(7L))
  metadata <- data.frame(x = c(0, 1, 2, 3, 4, 5, 20), y = 0,
                         domain = c(rep("A", 3), rep("B", 4)), row.names = names)
  expression <- matrix(0, nrow = 4L, ncol = 7L, dimnames = list(c("L1", "R1", "L2", "R2"), names))
  expression["L1", "spot_1"] <- 2
  expression["R1", c("spot_2", "spot_7")] <- 3
  expression["L2", "spot_7"] <- 4
  expression["R2", "spot_6"] <- 0.5
  candidates <- data.frame(candidate_key = c("pair_001", "pair_002"), ligand = c("L1", "L2"), receptor = c("R1", "R2"))
  object <- create_object(expression, metadata, candidates)
  object@lrpairs$lr.signaling <- object@database$interaction
  tensor <- native_spatial(object)
  stopifnot(identical(as.integer(dim(tensor)), c(7L, 7L, 2L)),
            isTRUE(all.equal(tensor["spot_1", "spot_2", "pair_001"], 6 / 6.5)),
            isTRUE(all.equal(tensor["spot_1", "spot_7", "pair_001"], 6 / 6.5 * (10 / 20))),
            tensor["spot_2", "spot_1", "pair_001"] == 0,
            isTRUE(all.equal(tensor["spot_7", "spot_6", "pair_002"], 2 / 2.5)))
  message("Native tensor smoke test PASS")
}

run_conditions <- function(design, replicates, dropout_rates) {
  directory <- file.path(Sys.getenv("PLANTCELLCHAT_INPUT_ROOT", unset = "inputs"), design)
  result_root <- Sys.getenv("PLANTCELLCHAT_RESULT_ROOT", unset = "results")
  metadata <- read.csv(file.path(directory, "coordinates.csv"), row.names = 1L, check.names = FALSE)
  candidates <- read.csv(file.path(directory, "candidates.csv"), check.names = FALSE)
  positions <- as.matrix(metadata[c("x", "y")])
  nearest <- FNN::get.knn(positions, k = 5)$nn.index
  neighbors <- cbind(rep(seq_len(nrow(metadata)), times = ncol(nearest)), as.vector(nearest))
  dir.create(result_root, recursive = TRUE, showWarnings = FALSE)
  conditions <- expand.grid(dropout = dropout_rates, replicate = replicates)
  for (condition in seq_len(nrow(conditions))) {
    key <- sprintf("replicate_%02d", conditions$replicate[condition])
    dropout <- conditions$dropout[condition]
    stem <- if (dropout == 0L) key else sprintf("%s_dropout_%02d", key, dropout)
    message(design, " ", stem)
    expression <- t(as.matrix(read.csv(file.path(directory, paste0(stem, ".csv")), row.names = 1L,
                                       check.names = FALSE)))
    object <- create_object(expression, metadata, candidates)
    filtered <- IdentifyOverExpressedGenes(object)
    filtered <- ExtractOverExpressedInteractions(filtered)
    native <- summarize_tensor(native_spatial(filtered), candidates, neighbors)
    names(native)[-1L] <- paste0("screened_", names(native)[-1L])
    if (all(native$screened_retained)) {
      fixed <- native
      names(fixed)[-1L] <- sub("^screened_", "", names(fixed)[-1L])
    } else {
      object@lrpairs$lr.signaling <- object@database$interaction
      fixed <- summarize_tensor(native_spatial(object), candidates, neighbors)
    }
    screened_indices <- which(native$screened_retained)
    if (length(screened_indices)) {
      stopifnot(isTRUE(all.equal(fixed$all_distinct_mean[screened_indices], native$screened_all_distinct_mean[screened_indices])),
                isTRUE(all.equal(fixed$native_k5_mean[screened_indices], native$screened_native_k5_mean[screened_indices])))
    }
    stopifnot(all(fixed$retained), identical(fixed$candidate_key, native$candidate_key))
    output <- cbind(design = design, replicate = key, dropout_pct = dropout, fixed, native[-1L])
    write.csv(output, file.path(result_root, paste0(design, "_", stem, "_scores.csv")), row.names = FALSE)
    message("Retained after native screening: ", sum(native$screened_retained), " / ", nrow(native))
  }
}

args <- commandArgs(trailingOnly = TRUE)
smoke_test()
if (length(args) > 0L) {
  stopifnot(args[[1]] %in% c("original", "alternative"), length(args) > 1L)
  rates <- as.integer(strsplit(Sys.getenv("PLANTCELLCHAT_DROPOUT_RATES", unset = "0"), ",", fixed = TRUE)[[1L]])
  stopifnot(all(rates %in% c(0L, 20L, 40L, 60L, 80L)))
  reps <- as.integer(args[-1L])
  stopifnot(all(reps %in% seq_len(10L)))
  run_conditions(args[[1]], reps, rates)
}
