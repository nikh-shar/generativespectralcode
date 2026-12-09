# Fit and sample a Gaussian mixture of training latent codes.

import math
import torch
from settings import check
from runtime import batches, ensure_finite, generator


@torch.inference_mode()
def posterior_codes(model, data, draws, batch_size, seed):
    # Fit the prior to training posteriors only, with repeated draws per subject.
    model.eval()
    rng = generator(data["x"].device, seed)
    return torch.cat(
        [
            model.encode(data["x"][ids], generator=rng)[0]
            for _ in range(draws)
            for ids in batches(data["indices"]["train"], batch_size)
        ]
    )


def log_probabilities(x, means, factors, weights):
    # Return one weighted log density per sample and mixture component.
    differences = (x[None] - means[:, None]).transpose(1, 2)
    whitened = torch.linalg.solve_triangular(factors, differences, upper=False)
    log_det = 2 * factors.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return (
        weights.log()[:, None]
        - 0.5 * (whitened.square().sum(1) + log_det[:, None] + x.shape[1] * math.log(2 * math.pi))
    ).T


@torch.inference_mode()
def fit_gmm(codes, opts, seed):
    # Use float64 for the full-covariance mixture updates.
    check(codes.is_cuda and codes.ndim == 2, "The GMM requires a CUDA matrix of posterior draws.")
    check(opts["covariance_type"] == "full", "The Gaussian mixture uses full covariance.")
    x = codes.double()
    ensure_finite(x, "training latent codes")
    count, dim = x.shape
    k = opts["gmm_components"]
    check(count >= k, "More mixture components than latent observations.")
    centered = x - x.mean(0)
    global_cov = centered.T @ centered / count
    ridge = opts["gmm_floor"] * global_cov.diag().clamp_min(1e-6)

    def regularize(cov):
        # Shrink off-diagonal covariance and add a floor after restoring symmetry.
        cov = (cov + cov.transpose(-1, -2)) * 0.5
        diag = cov.diagonal(dim1=-2, dim2=-1).clamp_min(0)
        return (1 - opts["gmm_shrinkage"]) * cov + torch.diag_embed(
            opts["gmm_shrinkage"] * diag + ridge
        )

    means = x[torch.randperm(count, device=x.device, generator=generator(x.device, seed))[:k]]
    weights = x.new_full((k,), 1 / k)
    factors = torch.linalg.cholesky(regularize(global_cov)).expand(k, dim, dim)
    for _ in range(opts["gmm_iters"]):
        terms = log_probabilities(x, means, factors, weights)
        # Normalize in log space to keep small component probabilities usable.
        r = (terms - terms.logsumexp(1, keepdim=True)).exp()
        counts = r.sum(0)
        # Nearly empty components need a floor to keep their updates stable.
        supported = counts > 1e-6
        denom = counts.clamp_min(1e-6)
        means = torch.where(supported[:, None], r.T @ x / denom[:, None], means)
        centered = x[None] - means[:, None]
        covariance_sums = (centered.transpose(1, 2) * r.T[:, None]) @ centered
        cov = torch.where(
            supported[:, None, None], covariance_sums / denom[:, None, None], global_cov
        )
        factors = torch.linalg.cholesky(regularize(cov))
        weights = denom / denom.sum()
    score = log_probabilities(x, means, factors, weights).logsumexp(1).mean() / dim
    ensure_finite(score, "GMM log probability")
    return dict(
        means=means,
        factors=factors.contiguous(),
        weights=weights,
        iterations=opts["gmm_iters"],
        train_log_density_per_latent=float(score),
        covariance_type=opts["covariance_type"],
    )


@torch.inference_mode()
def draw_latents(fit, count, seed, temperature):
    # Temperature scales the noise within each component, leaving its mean in place.
    check(
        0.85 <= temperature <= 1.10 and count > 0 and seed >= 0,
        "Invalid covariance temperature, count or seed.",
    )
    means = fit["means"]
    component = torch.multinomial(
        fit["weights"], count, replacement=True, generator=generator(means.device, seed + 1)
    )
    noise = torch.randn(
        count,
        means.shape[1],
        device=means.device,
        dtype=means.dtype,
        generator=generator(means.device, seed),
    )
    codes = torch.empty_like(noise)
    for j, factor in enumerate(fit["factors"]):
        selected = component == j
        codes[selected] = means[j] + temperature * (noise[selected] @ factor.T)
    return codes.float()


def unstandardize(x, data):
    return x * torch.as_tensor(data["scale"], device=x.device) + torch.as_tensor(
        data["mean"], device=x.device
    )


def fitted_prior(model, data, config):
    options = config["prior"]
    training = config["training"]
    codes = posterior_codes(
        model, data, options["posterior_draws"], training["batch_size"], training["seed"] + 3000000
    )
    result = fit_gmm(codes, options, training["seed"] + 3000001)
    result.update(n_train=len(data["indices"]["train"]), n_posterior_samples=len(codes))
    return result
