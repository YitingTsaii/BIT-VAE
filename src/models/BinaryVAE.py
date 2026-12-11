import torch
import torch.nn as nn


class BinaryVAE(nn.Module):

    def __init__(
        self,
        input_dim,
        latent_dim,
        hidden_dims
    ):
        """
        Variational Autoencoder for binary vectors.

        Args:
            input_dim: Dimension of binary input vector
            latent_dim: Dimension of latent space
            hidden_dims: Hidden layer sizes for MLP
        """

        super().__init__()

        h1, h2, h3 = hidden_dims

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),

            nn.Linear(h1, h2),
            nn.ReLU(),

            nn.Linear(h2, h3),
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(h3, latent_dim)
        self.fc_logvar = nn.Linear(h3, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h3),
            nn.ReLU(),

            nn.Linear(h3, h2),
            nn.ReLU(),

            nn.Linear(h2, h1),
            nn.ReLU(),

            nn.Linear(h1, input_dim)
        )

    def encode(self, x):
        """
        Encodes input into latent distribution parameters.
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Samples z using reparameterization trick.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std

        return z

    def decode(self, z):
        """
        Decodes latent variable into reconstruction logits.
        """
        recon_logits = self.decoder(z)
        return recon_logits

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_logits = self.decode(z)

        return recon_logits, mu, logvar
    

