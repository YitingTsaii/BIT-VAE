library(fmatrix)

# to run
# $ Rscript scripts/simulate_data.R

# changeable inputs
sim_list <- list(beta = NULL, Fmat = list())
beta_values <- c(-0.9, -0.7, -0.5, 0, 100)
ntip <- 20
nsamples_per_beta <- 2000
mode <- "train" # "train" or "val" or "test"
out_dir <- paste0("./data/ntip", ntip)


# simulation
for (i in 1:length(beta_values)) {
  print(paste0("beta = ", beta_values[i]))
  beta <- beta_values[i]
  enc <- rEncod(m = nsamples_per_beta, n=ntip, distr="BF", b = beta, type = "encod")
  for (j in 1:nsamples_per_beta) {
    Fmat <- Fmat_from_myencod(enc[[j]])
    sim_list$beta[length(sim_list$beta)+1] <- beta
    sim_list$Fmat[[length(sim_list$Fmat)+1]] <- Fmat
  }
}


write.csv(sim_list$beta, paste0(out_dir, "/beta",  "_", mode, ".csv"), row.names = FALSE)


# lower triangle below subdiagonal
extract_deep_lower <- function(mat) {
  # Extract elements where Row Index > Column Index + 1
  return(mat[row(mat) > (col(mat) + 1)])
}

Fmat_below_sub <- sapply(sim_list$Fmat, extract_deep_lower)
Fmat_below_sub <- as.data.frame(t(Fmat_below_sub))
write.csv(Fmat_below_sub, paste0(out_dir, "/Fij",  "_", mode, ".csv"), row.names = FALSE)

