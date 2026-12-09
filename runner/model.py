# A CNN variational autoencoder with learned pooling and unpooling.
# Adapted from ToothForge: https://arxiv.org/abs/2506.02702

import torch
from torch import nn
from torch.nn import functional as F

from settings import K, check, report_bands


class BandVAE(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.modes = architecture.get("modes", K)
        channels = architecture["channels"]
        lengths = [self.modes, *architecture["pooled_lengths"]]
        check(
            len(channels) == len(lengths) - 1 and len(channels) > 0,
            "One channel count and pooled length are required per CNN level.",
        )
        self.latent_dims = (architecture["latent_dim"],)
        latent = self.latent_dims[0]
        channel_path = [4, *channels]
        self.encoder_convs = nn.ModuleList(
            nn.Conv1d(channel_path[i], channel_path[i + 1], kernel_size=3, padding=1)
            for i in range(len(channels))
        )
        self.downsampling = nn.ParameterList(
            nn.Parameter(torch.empty(lengths[i], lengths[i + 1])) for i in range(len(channels))
        )
        bottleneck = channels[-1] * lengths[-1]
        self.mean = nn.Linear(bottleneck, latent)
        self.logvar = nn.Linear(bottleneck, latent)
        self.decoder_seed = nn.Linear(latent, bottleneck)
        rev_lengths = list(reversed(lengths))
        rev_channels = list(reversed(channel_path))
        rev_channels[-1] = rev_channels[-2]
        self.upsampling = nn.ParameterList(
            nn.Parameter(torch.empty(rev_lengths[i], rev_lengths[i + 1]))
            for i in range(len(channels))
        )
        self.decoder_convs = nn.ModuleList(
            nn.Conv1d(rev_channels[i], rev_channels[i + 1], kernel_size=3, padding=1)
            for i in range(len(channels))
        )
        self.final_conv = nn.Conv1d(rev_channels[-1] + 1, 3, kernel_size=3, padding=1)
        self.coarse_length = lengths[-1]
        self.coarse_channels = channels[-1]
        for mat in (*self.downsampling, *self.upsampling):
            nn.init.xavier_uniform_(mat)

    def encode(self, x, sample=True, generator=None):
        check(
            x.ndim == 3 and x.shape[1:] == (self.modes, 3),
            f"Expected [batch, {self.modes}, 3] coefficients.",
        )
        # Conv1D expects [batch, channels, modes].
        h = x.transpose(1, 2).contiguous()
        # Give the convolutions each coefficient's position in the mode sequence.
        h = torch.cat(
            (
                h,
                torch.linspace(-1, 1, self.modes, device=h.device, dtype=h.dtype)
                .view(1, 1, self.modes)
                .expand(len(h), -1, -1),
            ),
            dim=1,
        )
        for convolution, pooling in zip(self.encoder_convs, self.downsampling):
            h = F.elu(convolution(h)) @ pooling
        h = h.flatten(1)
        mean, logvar = self.mean(h), self.logvar(h).clamp(-12.0, 6.0)
        z = mean
        if sample:
            noise = torch.randn(
                mean.shape, device=mean.device, dtype=mean.dtype, generator=generator
            )
            # This sampling form lets gradients flow through mean and logvar.
            z = mean + (0.5 * logvar).exp() * noise
        kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).sum(1)
        return z, kl[:, None]

    def decode(self, z):
        # Return normalized XYZ coefficients for every retained mode.
        check(z.ndim == 2 and z.shape[1] == self.latent_dims[0], "Wrong latent dimension.")
        h = self.decoder_seed(z).reshape(len(z), self.coarse_channels, self.coarse_length)
        for unpooling, convolution in zip(self.upsampling, self.decoder_convs):
            h = F.elu(convolution(h @ unpooling))
        h = torch.cat(
            (
                h,
                torch.linspace(-1, 1, self.modes, device=h.device, dtype=h.dtype)
                .view(1, 1, self.modes)
                .expand(len(h), -1, -1),
            ),
            dim=1,
        )
        return self.final_conv(h).transpose(1, 2).contiguous()

    def forward(self, x, sample=True, generator=None):
        z, kls = self.encode(x, sample, generator)
        return self.decode(z), kls, z


def band_mse(prediction, target):
    # Keep one error per subject and coefficient range for weighting and reporting.
    return torch.stack(
        [
            (prediction[:, lo:hi] - target[:, lo:hi]).square().mean((1, 2))
            for lo, hi in report_bands(prediction.shape[1])
        ],
        dim=1,
    )
