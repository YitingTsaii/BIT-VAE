import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import MDS

from src.datasets.Fij_bij_conversion import bij_vecs_to_Fij_vecs
from sklearn.metrics import pairwise_distances

DEFAULT_COLORS = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
]


def _collect_loader_data(model, data_loader, device, mode="sampling"):
    """
    Collect inputs, encoder means, reconstructions and beta labels from a loader.

    Args:
        model: the trained VAE model to use for encoding/decoding
        data_loader: PyTorch DataLoader providing (input, beta) batches
        device: torch device to run computations on
        mode: Two modes of transforming decoder probabilities into binary outputs:
              'rounding' uses hard threshold at 0.5; 
              'sampling' uses Bernoulli sampling from the decoder probabilities.
    """
    if mode not in ("rounding", "sampling"):
        raise ValueError("mode must be 'rounding' or 'sampling'")

    model.eval()

    binary_inputs = []
    original_fij_inputs = []
    latent_embeddings = []
    reconstructed_binary = []
    reconstructed_fij = []
    beta_values = []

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

            # original_bij = x.clone()
            # original_bij[original_bij == 0.5] = 1.0

            binary_inputs.append(x.detach().cpu().numpy())
            # original_fij_inputs.append(bij_vecs_to_Fij_vecs(original_bij.detach().cpu().numpy()))
            original_fij_inputs.append(bij_vecs_to_Fij_vecs(x.detach().cpu().numpy()))
            latent_embeddings.append(mu.detach().cpu().numpy())
            reconstructed_binary.append(recon_binary.detach().cpu().numpy())
            reconstructed_fij.append(bij_vecs_to_Fij_vecs(recon_binary.detach().cpu().numpy()))
            beta_values.append(batch_beta.detach().cpu().numpy().reshape(-1))

    return (
        np.concatenate(binary_inputs, axis=0),
        np.concatenate(original_fij_inputs, axis=0),
        np.concatenate(latent_embeddings, axis=0),
        np.concatenate(reconstructed_binary, axis=0),
        np.concatenate(reconstructed_fij, axis=0),
        np.concatenate(beta_values, axis=0),
    )


def latent_to_bij(latent_embedding, model, device, mode="rounding"):
    """Decode latent embeddings into bij vectors using rounding or sampling."""
    if mode not in ("rounding", "sampling"):
        raise ValueError("mode must be 'rounding' or 'sampling'")

    latent_embedding = np.asarray(latent_embedding, dtype=np.float32)
    was_one_dimensional = latent_embedding.ndim == 1
    if latent_embedding.ndim == 0:
        raise ValueError("latent_embedding must have at least one dimension")
    if was_one_dimensional:
        latent_embedding = latent_embedding[None, :]

    model.eval()
    with torch.no_grad():
        latent_tensor = torch.tensor(latent_embedding, device=device)
        decoded_probabilities = torch.sigmoid(model.decode(latent_tensor))
        if mode == "rounding":
            decoded_bij = (decoded_probabilities >= 0.5).float()
        else:
            decoded_bij = torch.bernoulli(decoded_probabilities)

    decoded_bij = decoded_bij.cpu().numpy()
    return decoded_bij[0] if was_one_dimensional else decoded_bij


def _plot_discrete_colored_scatter(
    ax,
    points,
    labels,
    title,
    xlabel,
    ylabel,
    color_map=None,
    label_map=None,
):
    """Scatter plot colored by discrete labels."""
    unique_labels = np.unique(labels)

    for idx, label in enumerate(unique_labels):
        mask = labels == label
        if color_map is not None and label in color_map:
            col = color_map[label]
        else:
            col = DEFAULT_COLORS[idx]

        ax.scatter(
            points[mask, 0],
            points[mask, 1],
            s=30,
            alpha=0.65,
            color=col,
            label=(
                label_map.get(label, str(label))
                if label_map is not None
                else f"beta={label:g}"
            ),
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def _compute_mds(points, return_percent_explained=False):
    if points.shape[0] < 2:
        raise ValueError("MDS requires at least two samples.")

    mds = MDS(
        n_components=2,
        random_state=0,
        init="random",
        n_init=1,
        max_iter=300,
    )
    embedding = mds.fit_transform(points)
    if not return_percent_explained:
        return embedding

    squared_distances = pairwise_distances(points, metric="euclidean") ** 2
    row_means = squared_distances.mean(axis=1)
    centered_gram = -0.5 * (
        squared_distances
        - row_means[:, None]
        - row_means[None, :]
        + squared_distances.mean()
    )
    eigenvalues = np.linalg.eigvalsh(centered_gram)[::-1]
    total_eigenvalue = eigenvalues.sum()
    if np.isclose(total_eigenvalue, 0.0):
        percent_explained = np.full(2, np.nan)
    else:
        percent_explained = 100 * eigenvalues[:2] / total_eigenvalue

    return embedding, percent_explained


def plot_MDS_binaryVAE(
    model,
    data_loader,
    device,
    selected_betas=[-0.9, -0.7, -0.5, 0, 100],
    mode="sampling",
    F_medoid=False,
    _collected_data=None,
):
    """
    Plot the five-panel MDS summary. 
    MDS is computed on the full dataset first, then points are filtered for display based on the selected beta values.

    Args:
        model: the trained VAE model to use for encoding/decoding
        data_loader: PyTorch DataLoader providing (input, beta) batches
        device: torch device to run computations on
        selected_betas: list of beta values to include in the plot. 
                        Must be a subset of the beta values present in data [-0.9, -0.7, -0.5, 0, 100]
        mode: string, either "sampling" or "rounding", determines how the model is used for reconstruction.
        F_medoid: whether to compute and plot one reconstructed-Fij medoid per beta group.
    """
    if _collected_data is None:
        _collected_data = _collect_loader_data(
            model, data_loader, device, mode=mode
        )

    (
        binary_inputs,
        original_fij_inputs,
        latent_embeddings,
        reconstructed_binary,
        reconstructed_fij,
        beta_values,
    ) = _collected_data

    if latent_embeddings.shape[1] < 2:
        raise ValueError("The latent space must have at least 2 dimensions for this plot.")

    selected_betas = np.asarray(selected_betas).reshape(-1)
    if selected_betas.size == 0:
        raise ValueError("selected_betas must contain at least one beta value.")

    mask = np.isin(beta_values, selected_betas)
    if not np.any(mask):
        available_betas = np.unique(beta_values)
        raise ValueError(
            f"No samples found for selected_betas={selected_betas.tolist()}. "
            f"Available betas: {available_betas.tolist()}"
        )

    binary_mds, binary_percent_explained = _compute_mds(
        binary_inputs, return_percent_explained=True
    )
    original_fij_mds, original_fij_percent_explained = _compute_mds(
        original_fij_inputs, return_percent_explained=True
    )
    reconstructed_binary_mds, reconstructed_binary_percent_explained = _compute_mds(
        reconstructed_binary, return_percent_explained=True
    )
    reconstructed_fij_mds, reconstructed_fij_percent_explained = _compute_mds(
        reconstructed_fij, return_percent_explained=True
    )
    latent_2d = latent_embeddings[:, :2]

    beta_values_filtered = beta_values[mask]
    binary_mds_filtered = binary_mds[mask]
    original_fij_mds_filtered = original_fij_mds[mask]
    latent_2d_filtered = latent_2d[mask]
    reconstructed_binary_mds_filtered = reconstructed_binary_mds[mask]
    reconstructed_fij_mds_filtered = reconstructed_fij_mds[mask]

    mean_latent_points = []
    mean_betas = []
    for beta in selected_betas:
        beta_mask = np.isclose(beta_values, beta)
        if not np.any(beta_mask):
            continue
        mean_latent_points.append(latent_embeddings[beta_mask].mean(axis=0))
        mean_betas.append(beta)

    mean_latent_points = np.asarray(mean_latent_points)
    mean_betas = np.asarray(mean_betas)
    fij_medoid_points = np.empty((0, original_fij_inputs.shape[1]))
    fij_medoid_betas = np.empty(0)
    if len(mean_latent_points) > 0:
        mean_bij = latent_to_bij(
            mean_latent_points,
            model=model,
            device=device,
            mode="sampling",
        )
        mean_fij = bij_vecs_to_Fij_vecs(mean_bij)
        sample_count = len(reconstructed_binary)
        if F_medoid:
            fij_medoid_points = []
            fij_medoid_betas = []
            for beta in mean_betas:
                beta_mask = np.isclose(beta_values, beta)
                beta_fij_points = reconstructed_fij[beta_mask]
                distance_matrix = pairwise_distances(
                    beta_fij_points,
                    metric="euclidean",
                )
                medoid_index = np.argmin(distance_matrix.sum(axis=1))
                fij_medoid_points.append(beta_fij_points[medoid_index])
                fij_medoid_betas.append(beta)
            fij_medoid_points = np.asarray(fij_medoid_points)
            fij_medoid_betas = np.asarray(fij_medoid_betas)

        reconstructed_binary_with_means = np.vstack(
            [reconstructed_binary, mean_bij]
        )
        reconstructed_fij_with_means = np.vstack(
            [reconstructed_fij, mean_fij, fij_medoid_points]
        )
        reconstructed_binary_mds_for_plot, reconstructed_binary_percent_explained = _compute_mds(
            reconstructed_binary_with_means,
            return_percent_explained=True,
        )
        reconstructed_fij_mds_for_plot, reconstructed_fij_percent_explained = _compute_mds(
            reconstructed_fij_with_means,
            return_percent_explained=True,
        )
    else:
        mean_bij = np.empty((0, binary_inputs.shape[1]))
        mean_fij = np.empty((0, original_fij_inputs.shape[1]))
        sample_count = len(reconstructed_binary)
        reconstructed_binary_mds_for_plot = reconstructed_binary_mds
        reconstructed_fij_mds_for_plot = reconstructed_fij_mds

    def report_nearest_cluster_means(
        space_name,
        points,
        cluster_means,
        cluster_betas=None,
    ):
        if cluster_betas is None:
            cluster_betas = mean_betas

        if "medoid" in space_name:
            print(f"Closest {space_name} by source beta:")
        else:
            print(f"Closest {space_name} cluster mean by source beta:")
        total_correct = 0
        total_samples = 0
        for beta in mean_betas:
            beta_mask = np.isclose(beta_values, beta)
            source_points = points[beta_mask]
            distances = np.linalg.norm(
                source_points[:, None, :] - cluster_means[None, :, :],
                axis=2,
            )
            nearest_indices = np.argmin(distances, axis=1)
            nearest_betas = cluster_betas[nearest_indices]
            unique_betas, counts = np.unique(nearest_betas, return_counts=True)
            counts_by_beta = dict(zip(unique_betas.tolist(), counts.tolist()))
            percentages_by_beta = dict(
                zip(
                    unique_betas.tolist(),
                    (100 * counts / len(source_points)).round(2).tolist(),
                )
            )
            print(
                f"beta={beta:g}: counts={counts_by_beta}, "
                f"percentages={percentages_by_beta}"
            )
            total_correct += int(np.sum(nearest_betas == beta))
            total_samples += len(source_points)

        if total_samples:
            print(
                f"Overall same-beta closest {space_name} percentage: "
                f"{100 * total_correct / total_samples:.2f}%"
            )

    if len(mean_latent_points) > 0:
        report_nearest_cluster_means(
            "latent",
            latent_embeddings[:, :2],
            mean_latent_points[:, :2],
        )
        report_nearest_cluster_means("bij", reconstructed_binary, mean_bij)
        report_nearest_cluster_means("Fij", reconstructed_fij, mean_fij)
        if F_medoid:
            report_nearest_cluster_means(
                "Fij medoid",
                reconstructed_fij,
                fij_medoid_points,
                cluster_betas=fij_medoid_betas,
            )

    # build a consistent beta -> color mapping based on the full dataset's beta ordering
    full_betas = np.unique(beta_values)
    color_map = {}
    for i, b in enumerate(full_betas):
        color_map[b] = DEFAULT_COLORS[i]

    def mds_axis_labels(percent_explained):
        return (
            f"MDS Axis 1 ({percent_explained[0]:.2f}%)",
            f"MDS Axis 2 ({percent_explained[1]:.2f}%)",
        )

    binary_xlabel, binary_ylabel = mds_axis_labels(binary_percent_explained)
    original_fij_xlabel, original_fij_ylabel = mds_axis_labels(
        original_fij_percent_explained
    )
    reconstructed_binary_xlabel, reconstructed_binary_ylabel = mds_axis_labels(
        reconstructed_binary_percent_explained
    )
    reconstructed_fij_xlabel, reconstructed_fij_ylabel = mds_axis_labels(
        reconstructed_fij_percent_explained
    )

    fig, axes = plt.subplots(1, 5, figsize=(34, 5), constrained_layout=False)

    _plot_discrete_colored_scatter(
        axes[0],
        original_fij_mds_filtered,
        beta_values_filtered,
        "MDS of Input $F_{ij}$",
        original_fij_xlabel,
        original_fij_ylabel,
        color_map=color_map,
    )
    _plot_discrete_colored_scatter(
        axes[1],
        binary_mds_filtered,
        beta_values_filtered,
        "MDS of Input $b_{ij}$",
        binary_xlabel,
        binary_ylabel,
        color_map=color_map,
    )
    _plot_discrete_colored_scatter(
        axes[2],
        latent_2d_filtered,
        beta_values_filtered,
        "2D Latent Embedding",
        "$z_1$",
        "$z_2$",
        color_map=color_map,
    )
    _plot_discrete_colored_scatter(
        axes[3],
        reconstructed_binary_mds_for_plot[:sample_count][mask],
        beta_values_filtered,
        "MDS of Output $\\hat{b_{ij}}$",
        reconstructed_binary_xlabel,
        reconstructed_binary_ylabel,
        color_map=color_map,
    )
    _plot_discrete_colored_scatter(
        axes[4],
        reconstructed_fij_mds_for_plot[:sample_count][mask],
        beta_values_filtered,
        "MDS of Output $\\hat{F_{ij}}$",
        reconstructed_fij_xlabel,
        reconstructed_fij_ylabel,
        color_map=color_map,
    )

    for axis in axes:
        axis.set_box_aspect(1)
        axis.set_title(axis.get_title(), fontsize=25)
        axis.set_xlabel(axis.get_xlabel(), fontsize=20)
        axis.set_ylabel(axis.get_ylabel(), fontsize=20)
        axis.tick_params(axis="both", labelsize=15)

    for mean_index, beta in enumerate(mean_betas):
        mean_color = color_map.get(
            beta,
            DEFAULT_COLORS[mean_index % len(DEFAULT_COLORS)],
        )
        axes[2].scatter(
            mean_latent_points[mean_index, 0],
            mean_latent_points[mean_index, 1],
            s=320,
            marker="o",
            color=mean_color,
            alpha=1,
            edgecolor="black",
            linewidth=1.5,
            zorder=4,
            label="_nolegend_",
        )
        axes[3].scatter(
            reconstructed_binary_mds_for_plot[sample_count + mean_index, 0],
            reconstructed_binary_mds_for_plot[sample_count + mean_index, 1],
            s=320,
            marker="o",
            color=mean_color,
            alpha=1,
            edgecolor="black",
            linewidth=1.5,
            zorder=4,
            label="_nolegend_",
        )
        axes[4].scatter(
            reconstructed_fij_mds_for_plot[sample_count + mean_index, 0],
            reconstructed_fij_mds_for_plot[sample_count + mean_index, 1],
            s=320,
            marker="o",
            color=mean_color,
            alpha=1,
            edgecolor="black",
            linewidth=1.5,
            zorder=4,
            label="_nolegend_",
        )

    if F_medoid:
        fij_medoid_start = sample_count + len(mean_betas)
        for medoid_index, beta in enumerate(fij_medoid_betas):
            medoid_color = color_map.get(
                beta,
                DEFAULT_COLORS[medoid_index % len(DEFAULT_COLORS)],
            )
            axes[4].scatter(
                reconstructed_fij_mds_for_plot[
                    fij_medoid_start + medoid_index,
                    0,
                ],
                reconstructed_fij_mds_for_plot[
                    fij_medoid_start + medoid_index,
                    1,
                ],
                s=320,
                marker="^",
                color=medoid_color,
                alpha=1,
                edgecolor="black",
                linewidth=1.5,
                zorder=4,
                label="_nolegend_",
            )

    legend_handles, legend_labels = axes[0].get_legend_handles_labels()
    legend_labels = [label.replace("beta=", r"$\beta$=") for label in legend_labels]
    shape_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=12,
            label="Latent mean",
        )
    ]
    shape_labels = ["Latent mean"]
    if F_medoid:
        shape_handles.append(
            Line2D(
                [0],
                [0],
                marker="^",
                linestyle="None",
                markerfacecolor="white",
                markeredgecolor="black",
                markersize=12,
                label="$F_{ij}$ medoid",
            )
        )
        shape_labels.append("$F_{ij}$ medoid")
    color_legend_handles = []
    for legend_handle in legend_handles:
        color = legend_handle.get_facecolors()[0]
        color_legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor=color,
                markeredgecolor=color,
                markersize=12,
            )
        )
    beta_count = len(legend_labels)
    beta_columns = max(1, int(np.ceil(beta_count / 6)))
    beta_rows = max(1, int(np.ceil(beta_count / beta_columns)))
    beta_box_height = 0.08 + 0.06 * beta_rows
    shape_box_height = 0.13
    legend_gap = 0.14
    legend_group_height = beta_box_height + shape_box_height + legend_gap
    legend_group_bottom = max(0.03, (1 - legend_group_height) / 2)
    shape_legend_center = legend_group_bottom + shape_box_height / 2
    color_legend_center = (
        legend_group_bottom
        + shape_box_height
        + legend_gap
        + beta_box_height / 2
    )
    fig.subplots_adjust(right=0.82, wspace=0.45)
    fig.legend(
        color_legend_handles,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.84, color_legend_center),
        ncol=beta_columns,
        fontsize=20,
        frameon=True,
    )
    fig.legend(
        shape_handles,
        shape_labels,
        loc="center left",
        bbox_to_anchor=(0.84, shape_legend_center),
        fontsize=20,
        frameon=True,
    )

    plt.show()
    return fig, axes




def plot_MDS_medoid_single_beta(model, data_loader, device, mode="sampling", chunk_size=64):
    """Plot bij, latent, and reconstructed-bij spaces with medoid markers."""
    def find_medoid_test_samples(loader):
        bij_vectors = []

        for batch_bij, _ in loader:
            bij_vectors.append(batch_bij.detach().cpu().numpy())

        bij_vectors = np.concatenate(bij_vectors, axis=0)
        distance_sums = np.zeros(len(bij_vectors), dtype=float)

        for start in range(0, len(bij_vectors), chunk_size):
            stop = min(start + chunk_size, len(bij_vectors))
            chunk = bij_vectors[start:stop]
            distances = np.sqrt(
                np.sum(
                    (chunk[:, None, :] - bij_vectors[None, :, :]) ** 2,
                    axis=2,
                )
            )
            distance_sums[start:stop] = distances.sum(axis=1)

        minimum_distance_sum = distance_sums.min()
        medoid_indices = np.flatnonzero(
            np.isclose(
                distance_sums,
                minimum_distance_sum,
                rtol=1e-12,
                atol=1e-10,
            )
        )
        return bij_vectors[medoid_indices]

    medoid_bij_vectors = find_medoid_test_samples(data_loader)
    print(f"Number of medoid candidates: {len(medoid_bij_vectors)}")
    print("Medoid bij vectors:")
    print(medoid_bij_vectors)

    (
        binary_inputs,
        _,
        latent_embeddings,
        reconstructed_binary,
        _,
        _,
    ) = _collect_loader_data(model, data_loader, device, mode=mode)

    medoid_indices = np.flatnonzero(
        np.any(
            np.all(
                np.isclose(
                    binary_inputs[:, None, :],
                    medoid_bij_vectors[None, :, :],
                ),
                axis=2,
            ),
            axis=1,
        )
    )
    if len(medoid_indices) == 0:
        raise ValueError("Could not locate the medoid candidates in the data loader.")

    binary_mds, binary_percent_explained = _compute_mds(
        binary_inputs, return_percent_explained=True
    )
    latent_2d = latent_embeddings[:, :2]
    latent_mean = latent_2d.mean(axis=0)

    with torch.no_grad():
        full_latent_mean = latent_embeddings.mean(axis=0)
        special_latents = torch.tensor(
            full_latent_mean[None, :],
            dtype=torch.float32,
            device=device,
        )
        special_probs = torch.sigmoid(model.decode(special_latents)).cpu().numpy()
        special_binary = (special_probs >= 0.5).astype(float)

    sample_count = len(binary_inputs)
    reconstructed_binary_with_special = np.vstack([reconstructed_binary, special_binary])

    reconstructed_binary_mds, reconstructed_binary_percent_explained = _compute_mds(
        reconstructed_binary_with_special,
        return_percent_explained=True,
    )

    binary_xlabel = f"MDS Axis 1 ({binary_percent_explained[0]:.2f}%)"
    binary_ylabel = f"MDS Axis 2 ({binary_percent_explained[1]:.2f}%)"
    reconstructed_binary_xlabel = (
        f"MDS Axis 1 ({reconstructed_binary_percent_explained[0]:.2f}%)"
    )
    reconstructed_binary_ylabel = (
        f"MDS Axis 2 ({reconstructed_binary_percent_explained[1]:.2f}%)"
    )

    fig, axes = plt.subplots(1, 3, figsize=(22, 7), constrained_layout=False)
    fig.subplots_adjust(bottom=0.27, wspace=0.35)
    plot_data = [
        (binary_mds, "MDS of Input $b_{ij}$", binary_xlabel, binary_ylabel),
        (latent_2d, "2D Latent Embedding", "$z_1$", "$z_2$"),
        (
            reconstructed_binary_mds[:sample_count],
            "MDS of Reconstructed $\hat{b_{ij}}$",
            reconstructed_binary_xlabel,
            reconstructed_binary_ylabel,
        ),
    ]

    medoid_scatter = None
    for ax, (points, title, xlabel, ylabel) in zip(axes, plot_data):
        ax.scatter(points[:, 0], points[:, 1], s=30, alpha=0.65, color="steelblue")
        medoid_scatter = ax.scatter(
            points[medoid_indices, 0],
            points[medoid_indices, 1],
            s=260,
            marker="o",
            color="forestgreen",
            edgecolor="black",
            linewidth=1.5,
            zorder=3,
        )
        ax.set_title(title, fontsize=25)
        ax.set_xlabel(xlabel, fontsize=20)
        ax.set_ylabel(ylabel, fontsize=20)
        ax.tick_params(axis="both", labelsize=15)
        ax.grid(True, alpha=0.25)

    latent_mean_scatter = axes[1].scatter(
        latent_mean[0],
        latent_mean[1],
        s=220,
        marker="o",
        color="darkorange",
        edgecolor="black",
        linewidth=1.5,
        zorder=3,
    )

    axes[2].scatter(
        reconstructed_binary_mds[sample_count, 0],
        reconstructed_binary_mds[sample_count, 1],
        s=220,
        marker="o",
        color="darkorange",
        edgecolor="black",
        linewidth=1.5,
        zorder=3,
    )

    fig.legend(
        [medoid_scatter, latent_mean_scatter],
        ["Medoid of Input $b_{ij}$", "Mean of Latent Embedding"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.05),
        ncol=2,
        fontsize=20,
        frameon=True,
    )

    plt.show()
    return fig, axes


