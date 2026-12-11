import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from src.datasets.Fij_bij_conversion import bij_vec_to_Fij_mat
from src.visualization.mds_plot import _collect_loader_data


def visualize_latent_space(
    model,
    device,
    mode="sampling",
    grid_size=50,
    ax=None,
    show=True,
):
    """
    Visualize how regions of a 2D latent space map to unique F-matrices.

    Args:
        model: trained decoder model.
        mode: "sampling" samples decoder probabilities with Bernoulli; "rounding" uses
              a 0.5 threshold.
        grid_size: number of points per latent axis.
          ax: optional matplotlib axes to draw on.
          show: whether to display the figure immediately.
    """
    if mode not in ("sampling", "rounding"):
        raise ValueError("mode must be 'sampling' or 'rounding'")

    # prior latent grid in 2D
    x_vals = np.linspace(-3, 3, grid_size)
    y_vals = np.linspace(-3, 3, grid_size)
    xx, yy = np.meshgrid(x_vals, y_vals)
    latent_grid = np.stack([xx.ravel(), yy.ravel()], axis=1)

    # decode the full prior grid
    model.eval()
    with torch.no_grad():
        z = torch.tensor(latent_grid, dtype=torch.float32, device=device)
        recon_logits = model.decode(z)
        recon_probs = torch.sigmoid(recon_logits)
        if mode == "rounding":
            recon_binary = (recon_probs >= 0.5).float().detach().cpu().numpy()
        else:
            recon_binary = torch.bernoulli(recon_probs).detach().cpu().numpy()

    # assign a class ID to each unique decoded bij outcome
    unique_bij_vectors, inverse_labels = np.unique(recon_binary, axis=0, return_inverse=True)
    num_classes = unique_bij_vectors.shape[0]
    region_map = inverse_labels.reshape(xx.shape)

    # one distinct color per class
    colors = plt.get_cmap("turbo", num_classes)(np.arange(num_classes))

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, num_classes + 0.5, 1), cmap.N)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    else:
        fig = ax.figure
    mesh = ax.pcolormesh(
        xx,
        yy,
        region_map,
        cmap=cmap,
        norm=norm,
        shading="nearest",
    )

    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$")
    ax.set_title(f"")
    ax.set_aspect("equal", adjustable="box")

    if num_classes > 5000:
        tick_step = 1000
    elif num_classes > 1000:
        tick_step = 100
    else:
        tick_step = 10
    cbar_ticks = np.arange(0, num_classes, tick_step)
    cbar = fig.colorbar(mesh, ax=ax, ticks=cbar_ticks)
    cbar.set_ticks(cbar_ticks)
    cbar.set_ticklabels([str(tick) for tick in cbar_ticks])
    cbar.ax.minorticks_off()
    cbar.set_label("Tree Shape")

    if show:
        plt.show()

    print(f"Number of unique decoded bij outcomes: {num_classes} from {grid_size * grid_size} points")
    print("Grid shape:", region_map.shape)

    return fig, ax

    # return {
    #     "unique_count": num_classes,
    #     "total_points": grid_size * grid_size,
    #     "diversity_percent": 100 * num_classes / (grid_size * grid_size),
    #     "region_map": region_map,
    #     "x_vals": x_vals,
    #     "y_vals": y_vals,
    # }


def find_distinct_latent_points_on_axis(
    model,
    device,
    grid_size=50,
    axis_value=0.0,
    min_num_Fmat=5,
    max_num_Fmat=20,
    axis="horizontal",
):
    """
    Search a horizontal or vertical latent line for distinct decoded F-matrices.

    The search always uses rounding, not sampling.
    For a horizontal search, z2 is fixed at axis_value and z1 varies.
    For a vertical search, z1 is fixed at axis_value and z2 varies.
    """
    if axis not in ("horizontal", "vertical"):
        raise ValueError("axis must be 'horizontal' or 'vertical'.")
    if min_num_Fmat < 1 or max_num_Fmat < min_num_Fmat:
        raise ValueError("Require 1 <= min_num_Fmat <= max_num_Fmat.")

    varying_axis = np.linspace(-3, 3, grid_size)
    fixed_axis = np.full_like(varying_axis, axis_value)
    if axis == "horizontal":
        z1_vals = varying_axis
        z2_vals = fixed_axis
    else:
        z1_vals = fixed_axis
        z2_vals = varying_axis
    latent_points = np.stack([z1_vals, z2_vals], axis=1)

    model.eval()
    seen_signatures = set()
    selected_points = []
    selected_fij_mats = []
    selected_bij_vecs = []

    with torch.no_grad():
        z = torch.tensor(latent_points, dtype=torch.float32, device=device)
        recon_logits = model.decode(z)
        recon_probs = torch.sigmoid(recon_logits)
        recon_binary = (recon_probs >= 0.5).float().detach().cpu().numpy()

    for point, bij_vec in zip(latent_points, recon_binary):
        fij_mat = bij_vec_to_Fij_mat(bij_vec)
        signature = tuple(np.round(fij_mat, 6).ravel())

        if signature in seen_signatures:
            continue

        seen_signatures.add(signature)
        selected_points.append(point)
        selected_fij_mats.append(fij_mat)
        selected_bij_vecs.append(bij_vec)

        if len(selected_points) >= max_num_Fmat:
            break

    if len(selected_points) < min_num_Fmat:
        raise ValueError(
            f"Only found {len(selected_points)} distinct F-matrices along the {axis} line; "
            f"try increasing grid_size or changing axis_value."
        )

    points_df = pd.DataFrame(selected_points, columns=["z1", "z2"])
    points_df["class_id"] = range(len(selected_points))

    print("Selected latent points:")
    print(points_df.to_string(index=False))
    print(
        f"\nFound {len(selected_points)} distinct F-matrices along "
        f"the {axis} line at axis_value={axis_value}."
    )

    return selected_points, selected_bij_vecs, selected_fij_mats


def distinct_latent_F_heat_map(
    model,
    device,
    grid_size=50,
    axis_value=0.0,
    min_num_Fmat=5,
    max_num_Fmat=20,
    axis="horizontal",
):
    """Plot pairwise Frobenius distances for distinct latent-line F-matrices."""
    selected_points, _, selected_fij_mats = find_distinct_latent_points_on_axis(
        model=model,
        device=device,
        grid_size=grid_size,
        axis_value=axis_value,
        min_num_Fmat=min_num_Fmat,
        max_num_Fmat=max_num_Fmat,
        axis=axis,
    )

    selected_fij_mats = np.asarray(selected_fij_mats)
    if selected_fij_mats.ndim != 3:
        raise ValueError(
            "Expected selected_fij_mats to have shape (n, m, m), "
            f"got {selected_fij_mats.shape}"
        )

    pairwise_dist_matrix = np.sqrt(
        np.sum(
            (
                selected_fij_mats[:, None, :, :]
                - selected_fij_mats[None, :, :, :]
            ) ** 2,
            axis=(2, 3),
        )
    )

    matrix_labels = [str(idx + 1) for idx in range(len(selected_points))]

    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(pairwise_dist_matrix, cmap="viridis")
    ax.set_xticks(range(len(matrix_labels)))
    ax.set_yticks(range(len(matrix_labels)))
    ax.set_xticklabels(matrix_labels, fontsize=15)
    ax.set_yticklabels(matrix_labels, fontsize=15)
    ax.set_xlabel("Tree Shape", fontsize=18)
    ax.set_ylabel("Tree Shape", fontsize=18)
    ax.tick_params(axis="both", labelsize=12)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Distance", fontsize=18)
    colorbar.ax.tick_params(labelsize=12)

    for row_idx in range(pairwise_dist_matrix.shape[0]):
        for col_idx in range(pairwise_dist_matrix.shape[1]):
            rgba_color = image.cmap(
                image.norm(pairwise_dist_matrix[row_idx, col_idx])
            )
            luminance = (
                0.2126 * rgba_color[0]
                + 0.7152 * rgba_color[1]
                + 0.0722 * rgba_color[2]
            )
            ax.text(
                col_idx,
                row_idx,
                f"{pairwise_dist_matrix[row_idx, col_idx]:.1f}",
                ha="center",
                va="center",
                color="black" if luminance > 0.5 else "white",
                fontsize=9,
            )

    plt.tight_layout()
    plt.show()
    return pairwise_dist_matrix, fig, ax


def closest_mean(
    model,
    data_loader,
    device,
    selected_betas=[-0.9, -0.7, -0.5, 0, 100],
    mode="rounding",
):
    """Report which selected beta mean is closest to each latent beta cluster."""
    (
        _,
        _,
        latent_embeddings,
        _,
        _,
        beta_values,
    ) = _collect_loader_data(model, data_loader, device, mode=mode)

    selected_betas = np.asarray(selected_betas, dtype=float).reshape(-1)
    if selected_betas.size == 0:
        raise ValueError("selected_betas must contain at least one beta value.")

    latent_2d = latent_embeddings[:, :2]
    available_betas = np.unique(beta_values)
    selected_available_betas = [
        beta for beta in selected_betas
        if np.any(np.isclose(beta_values, beta))
    ]
    if not selected_available_betas:
        raise ValueError(
            f"None of selected_betas={selected_betas.tolist()} are present. "
            f"Available betas: {available_betas.tolist()}"
        )

    cluster_means = {}
    for beta in selected_available_betas:
        beta_mask = np.isclose(beta_values, beta)
        cluster_means[beta] = latent_2d[beta_mask].mean(axis=0)

    mean_betas = np.asarray(list(cluster_means), dtype=float)
    mean_vectors = np.vstack([cluster_means[beta] for beta in mean_betas])

    results = []
    total_samples = 0
    total_correct = 0

    for beta in selected_available_betas:
        beta_mask = np.isclose(beta_values, beta)
        beta_points = latent_2d[beta_mask]
        distances = np.sqrt(
            np.sum(
                (beta_points[:, None, :] - mean_vectors[None, :, :]) ** 2,
                axis=2,
            )
        )
        nearest_mean_indices = np.argmin(distances, axis=1)
        nearest_mean_betas = mean_betas[nearest_mean_indices]
        nearest_counts = pd.Series(nearest_mean_betas).value_counts()

        cluster_sample_count = len(beta_points)
        cluster_correct = int(np.sum(nearest_mean_betas == beta))
        total_samples += cluster_sample_count
        total_correct += cluster_correct

        for nearest_beta in mean_betas:
            count = int(nearest_counts.get(nearest_beta, 0))
            results.append(
                {
                    "source_beta": beta,
                    "nearest_mean_beta": nearest_beta,
                    "count": count,
                    "percentage": 100 * count / cluster_sample_count,
                }
            )

    results_df = pd.DataFrame(results)
    overall_percentage = 100 * total_correct / total_samples

    print("Nearest latent cluster mean by source beta:")
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"\nOverall same-beta nearest-mean percentage: {overall_percentage:.2f}%")
    print(f"Available beta values: {available_betas.tolist()}")

    return results_df, cluster_means


