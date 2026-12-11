import torch
import numpy as np
from src.datasets.Fij_bij_conversion import bij_vecs_to_Fij_vecs, bij_vec_to_Fij_mat
from src.utils.BF_MLE import get_mle_beta

def recon_accuracy_binaryVAE(model, data_loader, device):
    """
    Evaluate reconstruction error on a val/test set.
    The binary vector is built on a hard 0.5 threshold of the predicted probabilities.

    Args:
        model: the trained VAE model to use for encoding/decoding
        data_loader: the data loader for the validation/test set
        device: the device to use for computation

    Returns:
        1) MAE on the bij vector, ignoring entries equal to 0.5 in the input.
        2) MAE on the reconstructed Fij vector, after converting the original
           input (with 0.5 entries set to 1) and the thresholded reconstruction.
        3) Exact match percentage on the bij vector, considering only entries where the input is not 0.5.
    """
    model.eval()

    total_bij_mismatches = 0
    total_bij_compared = 0

    total_fij_abs_error = 0.0
    total_fij_entries = 0
    total_samples_compared = 0
    total_samples_exact_match = 0

    with torch.no_grad():
        for batch_X, _ in data_loader:
            x = batch_X.to(device).float()
            recon_logits, _, _ = model(x)
            recon_probs = torch.sigmoid(recon_logits)
            recon_binary = (recon_probs >= 0.5).float()

            bij_mask = (x != 0.5)
            bij_mismatches = (recon_binary != x) & bij_mask

            total_bij_mismatches += bij_mismatches.sum().item()
            total_bij_compared += bij_mask.sum().item()

            # per-sample exact match (consider only entries where bij_mask == True)
            # count a sample only if it has at least one comparable entry
            per_sample_compared_counts = bij_mask.sum(dim=1)
            has_compared = per_sample_compared_counts > 0
            if has_compared.any():
                # For positions not compared, treat as match (so all() checks only compared positions)
                per_sample_allmatch = (((recon_binary == x) | (~bij_mask)).all(dim=1)) & has_compared
                total_samples_compared += int(has_compared.sum().item())
                total_samples_exact_match += int(per_sample_allmatch.sum().item())

            target_bij = x.clone()
            target_bij[target_bij == 0.5] = 1.0

            target_bij_np = target_bij.detach().cpu().numpy()
            recon_bij_np = recon_binary.detach().cpu().numpy()

            target_Fij = bij_vecs_to_Fij_vecs(target_bij_np)
            recon_Fij = bij_vecs_to_Fij_vecs(recon_bij_np)

            total_fij_abs_error += abs(recon_Fij - target_Fij).sum()
            total_fij_entries += target_Fij.size

    bij_mae = (
        total_bij_mismatches / total_bij_compared
        if total_bij_compared > 0
        else float('nan')
    )
    fij_mae = (
        total_fij_abs_error / total_fij_entries
        if total_fij_entries > 0
        else float('nan')
    )

    exact_match_pct = (
        total_samples_exact_match / total_samples_compared
        if total_samples_compared > 0
        else float('nan')
    )

    return bij_mae, fij_mae, exact_match_pct


def count_unique_recon_rows_binaryVAE(model, data_loader, device, mode="sampling"):
    """
    Count unique reconstructed rows for the binary output and the derived Fij output on a val/test set.
    The reconstruction uses the encoder mean, applies a sigmoid to get the decoder outputs (probabilities), 
    and then converts to the reconstructed binary vectors and into Fij.

    Args:
        model: the trained VAE model to use for encoding/decoding
        data_loader: the data loader for the validation/test set
        device: the device to use for computation
        mode: Two modes of transforming decoder probabilities into binary outputs:
              'rounding' uses hard threshold at 0.5; 
              'sampling' uses Bernoulli sampling from the decoder probabilities.

    Returns:
        binary_unique_count, fij_unique_count, num_samples
    """
    if mode not in ("rounding", "sampling"):
        raise ValueError("mode must be 'rounding' or 'sampling'")

    model.eval()

    reconstructed_binary_rows = []
    reconstructed_fij_rows = []

    with torch.no_grad():
        for batch_X, _ in data_loader:
            x = batch_X.to(device).float()
            mu, _ = model.encode(x)
            recon_logits = model.decode(mu)
            recon_probs = torch.sigmoid(recon_logits)
            if mode == "rounding":
                recon_binary = (recon_probs >= 0.5).float()
            else:
                recon_binary = torch.bernoulli(recon_probs)

            recon_binary_np = recon_binary.detach().cpu().numpy()
            recon_fij_np = bij_vecs_to_Fij_vecs(recon_binary_np)

            reconstructed_binary_rows.append(recon_binary_np)
            reconstructed_fij_rows.append(recon_fij_np)

    reconstructed_binary_rows = np.concatenate(reconstructed_binary_rows, axis=0)
    reconstructed_fij_rows = np.concatenate(reconstructed_fij_rows, axis=0)

    binary_unique_count = np.unique(reconstructed_binary_rows, axis=0).shape[0]
    fij_unique_count = np.unique(reconstructed_fij_rows, axis=0).shape[0]
    num_samples = reconstructed_binary_rows.shape[0]

    return binary_unique_count, fij_unique_count, num_samples


def recon_beta_mle_recon_binaryVAE(
    model,
    data_loader,
    device,
    mode="rounding",
    mle_bounds=(-0.99, 100.0),
):
    """
    Reconstruct bij vectors, convert each to Fij matrix, and estimate beta via MLE.

    Args:
        model: trained VAE model used for reconstruction.
        data_loader: loader that yields (bij, beta).
        device: torch device for model computation.
        mode: 'rounding' uses hard threshold at 0.5;
              'sampling' uses Bernoulli sampling from decoder probabilities.
        mle_bounds: bounds passed to get_mle_beta.

    Returns:
        true_beta_vec (np.ndarray): true beta values from data_loader.
        mle_beta_vec (np.ndarray): estimated MLE beta for each reconstructed sample.
    """
    if mode not in ("rounding", "sampling"):
        raise ValueError("mode must be 'rounding' or 'sampling'")

    model.eval()

    true_beta_values = []
    mle_beta_values = []

    with torch.no_grad():
        for batch_X, batch_beta in data_loader:
            x = batch_X.to(device).float()
            mu, _ = model.encode(x)
            recon_logits = model.decode(mu)
            recon_probs = torch.sigmoid(recon_logits)

            if mode == "rounding":
                recon_binary = (recon_probs >= 0.5).float()
            else:
                recon_binary = torch.bernoulli(recon_probs)

            recon_binary_np = recon_binary.detach().cpu().numpy()
            batch_beta_np = batch_beta.detach().cpu().numpy().reshape(-1)

            for row in recon_binary_np:
                fij_mat = bij_vec_to_Fij_mat(row)
                mle_beta = get_mle_beta(fij_mat, bounds=mle_bounds)
                mle_beta_values.append(mle_beta)

            true_beta_values.extend(batch_beta_np.tolist())

    true_beta_vec = np.asarray(true_beta_values, dtype=float)
    mle_beta_vec = np.asarray(mle_beta_values, dtype=float)

    return true_beta_vec, mle_beta_vec


