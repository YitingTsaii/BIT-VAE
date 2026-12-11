import torch


def train_binary_VAE(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn,
    epochs,
    beta_kl, 
    device
):  
    
    model.to(device)

    history = {
        "train_loss": [],
        "train_bce": [],
        "train_kl": [],
        "val_loss": [],
        "val_bce": [],
        "val_kl": [],
    }


    for epoch in range(epochs):

        model.train()

        total_loss = 0
        total_bce = 0
        total_kl = 0

        for batch_X, _ in train_loader:
            x = batch_X.to(device).float()
            optimizer.zero_grad()
            recon_logits, mu, logvar = model(x)
            loss, bce_loss, kl_loss = loss_fn(
                recon_logits,
                x,
                mu,
                logvar,
                beta=beta_kl
            )

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_bce += bce_loss.item()
            total_kl += kl_loss.item()

        # epoch summary for training
        avg_loss = total_loss / len(train_loader.dataset)
        avg_bce = total_bce / len(train_loader.dataset)
        avg_kl = total_kl / len(train_loader.dataset)

        # Validation pass
        model.eval()
        val_total_loss = 0
        val_total_bce = 0
        val_total_kl = 0

        with torch.no_grad():
            for batch_X, _ in val_loader:
                x_val = batch_X.to(device).float()
                val_recon_logits, val_mu, val_logvar = model(x_val)
                val_loss, val_bce_loss, val_kl_loss = loss_fn(
                    val_recon_logits,
                    x_val,
                    val_mu,
                    val_logvar,
                    beta=beta_kl
                )
                val_total_loss += val_loss.item()
                val_total_bce += val_bce_loss.item()
                val_total_kl += val_kl_loss.item()

        avg_val_loss = val_total_loss / len(val_loader.dataset)
        avg_val_bce = val_total_bce / len(val_loader.dataset)
        avg_val_kl = val_total_kl / len(val_loader.dataset)

        # Store in history
        history["train_loss"].append(avg_loss)
        history["train_bce"].append(avg_bce)
        history["train_kl"].append(avg_kl)

        history["val_loss"].append(avg_val_loss)
        history["val_bce"].append(avg_val_bce)
        history["val_kl"].append(avg_val_kl)


        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {avg_loss:.4f} "
            f"BCE: {avg_bce:.4f} "
            f"KL: {avg_kl:.4f} "
            f"| Val Loss: {avg_val_loss:.4f} "
            f"Val BCE: {avg_val_bce:.4f} "
            f"Val KL: {avg_val_kl:.4f}"
        )

    return history