import torch
import torch.nn.functional as F

def binary_loss(recon_logits, x, mu, logvar, beta):

    mask = (x != 0.5).float()

    # Elementwise BCE
    bce = F.binary_cross_entropy_with_logits(
        recon_logits, 
        x, 
        reduction='none'
    )

    bce_loss = (bce * mask).sum() 

    kl_element = 1 + logvar - mu.pow(2) - logvar.exp()
    kl_loss = -0.5 * torch.sum(kl_element)

    # Total Loss
    total_loss = bce_loss + beta * kl_loss

    return total_loss, bce_loss, kl_loss


def test_loss_binaryVAE(model, data_loader, device):
    """
    Compute the mean test-set BCE and KL losses for a trained BinaryVAE.

    Returns:
        avg_bce_loss, avg_kl_loss
    """
    model.eval()
    total_bce = 0
    total_kl = 0

    with torch.no_grad():
        for batch_X, _ in data_loader:
            x = batch_X.to(device).float()
            recon_logits, mu, logvar = model(x)

            mask = (x != 0.5).float()

            # Elementwise BCE
            bce = F.binary_cross_entropy_with_logits(
                recon_logits, 
                x, 
                reduction='none'
            )

            bce_loss = (bce * mask).sum() 

            kl_element = 1 + logvar - mu.pow(2) - logvar.exp()
            kl_loss = -0.5 * torch.sum(kl_element)

            total_bce += bce_loss.item()
            total_kl += kl_loss.item()

    avg_bce = total_bce / len(data_loader.dataset)
    avg_kl = total_kl / len(data_loader.dataset)

    return avg_bce, avg_kl