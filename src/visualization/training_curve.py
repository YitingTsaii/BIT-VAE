import matplotlib.pyplot as plt


def plot_training_curves(history):

    # Plot training and validation losses together
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Total Loss
    axes[0].plot(epochs, history["train_loss"], linewidth=2, color='blue', label='Train')
    axes[0].plot(epochs, history["val_loss"], linewidth=2, color='blue', linestyle='--', label='Val')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Total Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # BCE Loss
    axes[1].plot(epochs, history["train_bce"], linewidth=2, color='green', label='Train')
    axes[1].plot(epochs, history["val_bce"], linewidth=2, color='green', linestyle='--', label='Val')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('BCE Loss')
    axes[1].set_title('BCE Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # KL Loss
    axes[2].plot(epochs, history["train_kl"], linewidth=2, color='red', label='Train')
    axes[2].plot(epochs, history["val_kl"], linewidth=2, color='red', linestyle='--', label='Val')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('KL Loss')
    axes[2].set_title('KL Loss')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Print final values
    print("\nTraining Summary:")
    print(f"Initial Train Total Loss: {history['train_loss'][0]:.4f}")
    print(f"Final Train Total Loss: {history['train_loss'][-1]:.4f}")
    print(f"Final Val Total Loss: {history['val_loss'][-1]:.4f}")
    print(f"Train Improvement: {(history['train_loss'][0] - history['train_loss'][-1]) / history['train_loss'][0] * 100:.1f}%")