"""v3 -- spatial-spectrum diagnostic of one arm's DiT training data (handoff_v3.md §3.5): cache reads, CPU.

On v3_eval.analysis_images evenly spaced rows of --split (default v3_eval.split), standardised with the arm's
stats.json: x = (mu - m) / s, var = exp(logvar) / s^2 and one posterior sample z = x + sqrt(var) * eps, which is
what PosteriorLatentDataset feeds the DiT.
  noise_frac_*   posterior-noise share of each channel's variance, E[var_c]; noise_floor is the DiT loss this
                 noise alone forces even with mu known: mean over channels of E_t[f_c / (f_c t^2 + (1 - t)^2)]
  lag1           adjacent-token correlation of z (mean of the horizontal and vertical lag-1 autocorrelation)
  hi_freq_power  share of the power of z at radial spatial frequency above half the Nyquist frequency
  channel_pr     participation ratio of the C x C channel covariance (effective number of channels)
  proxy_mse      velocity loss of the best LINEAR denoiser: z as a stationary Gaussian field, eigenvalues lam
                 of the C x C cross-spectral matrix at every spatial frequency (orthonormal FFT, normalised to
                 mean 1). For the Linear path x_t = t x1 + (1 - t) x0 with target x1 - x0 a component of variance
                 lam contributes lam / (t^2 lam + (1 - t)^2); averaged over t ~ logit-normal(0, 1), the
                 transport's training distribution (use_lognorm). It bounds the Bayes loss of the unconditional
                 model from above; an i.i.d. white latent gives white_reference (~1.74), smoother and more
                 redundant latents less. proxy_mse_by_t: the same at fixed t.
-> <run_root>/<name>/spectrum/<arm>/spectrum.json

Example  python scripts/v3_latent_spectrum.py <configs...> --arm T-vf --device cpu
"""
from __future__ import annotations

import _common  # noqa: I001

from pathlib import Path

import numpy as np
import torch

import _v3
from rwvae import datasets

T_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)


def build_parser():
    parser = _common.make_parser("Spatial-spectrum diagnostic of a v3 arm's posterior cache.")
    _v3.add_arm_arg(parser)
    parser.add_argument("--split", default=None, help="cache split (default: v3_eval.split)")
    return parser                                 # the common --seed (default 0 here) seeds the sample and t draws


def logit_normal_t(n: int, seed: int) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.random.default_rng(seed).standard_normal(n)))


def gauss_velocity_mse(lam, t) -> np.ndarray:
    """Mean over components of variance lam of the velocity MMSE lam / (t^2 lam + (1 - t)^2), for every t."""
    lam = np.asarray(lam, dtype=np.float64).reshape(-1, 1)
    t = np.asarray(t, dtype=np.float64).reshape(1, -1)
    return (lam / (t ** 2 * lam + (1 - t) ** 2)).mean(0)


def latent_spectrum(x: torch.Tensor, var: torch.Tensor, *, seed: int = 0, n_t: int = 20000) -> dict:
    """x [N, C, H, W] standardised posterior means, var [N, C, H, W] standardised posterior variances."""
    x, var = x.double(), var.double()
    g = torch.Generator().manual_seed(seed)
    z = x + var.sqrt() * torch.randn(x.shape, generator=g, dtype=torch.float64)
    n, c, h, w = z.shape
    Z = torch.fft.fft2(z, norm="ortho")
    zk = Z.permute(2, 3, 0, 1).reshape(h * w, n, c)
    lam = torch.linalg.eigvalsh(torch.einsum("kni,knj->kij", zk, zk.conj()) / n).clamp_min(0).flatten().numpy()
    lam = lam / lam.mean()
    power = (Z.abs() ** 2).mean((0, 1)).numpy()
    kr = np.hypot(*np.meshgrid(np.fft.fftfreq(h) * h, np.fft.fftfreq(w) * w, indexing="ij"))
    t = logit_normal_t(n_t, seed)
    f = var.mean((0, 2, 3)).numpy().reshape(-1, 1)
    sq = (z * z).mean()
    lag1 = 0.5 * float((z[..., :, :-1] * z[..., :, 1:]).mean() / sq + (z[..., :-1, :] * z[..., 1:, :]).mean() / sq)
    ev = torch.linalg.eigvalsh(torch.cov(z.transpose(0, 1).reshape(c, -1))).clamp_min(0)
    return {
        "n_images": n,
        "noise_frac_mean": float(f.mean()),
        "noise_frac_max": float(f.max()),
        "noise_floor": float((f / (f * t ** 2 + (1 - t) ** 2)).mean()),
        "lag1": lag1,
        "hi_freq_power": float(power[kr > min(h, w) / 4].sum() / power.sum()),
        "channel_pr": float(ev.sum() ** 2 / (ev ** 2).sum()),
        "proxy_mse": float(gauss_velocity_mse(lam, t).mean()),
        "proxy_mse_by_t": {f"{u:g}": float(v) for u, v in zip(T_GRID, gauss_velocity_mse(lam, T_GRID))},
        "white_reference": float(gauss_velocity_mse([1.0], t).mean()),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = _v3.apply_arm(_common.load_cfg(args), args.arm)
    out_dir = Path(args.out) if args.out else _common.stage_dir(cfg, "spectrum", args.arm)
    run = _common.open_run(__file__, cfg, out_dir, args)
    try:
        split = args.split or cfg["v3_eval"]["split"]
        stats = _v3.load_stats(cfg, args.arm)
        mu_dir, lv_dir = _v3.cache_dirs(cfg, args.arm, split)
        mu_cache, lv_cache = datasets.LatentCache(mu_dir), datasets.LatentCache(lv_dir)
        n = min(int(cfg["v3_eval"]["analysis_images"]), len(mu_cache))
        rows = np.linspace(0, len(mu_cache) - 1, n).round().astype(int)
        mu = torch.stack([mu_cache.get(int(i))[0] for i in rows]).double()
        logvar = torch.stack([lv_cache.get(int(i))[0] for i in rows]).double()
        m = torch.tensor(stats["mean"], dtype=torch.float64).view(-1, 1, 1)
        s = torch.tensor(stats["std"], dtype=torch.float64).view(-1, 1, 1)
        res = {"arm": args.arm, "split": split, "rate_nats_per_token": stats["rate_nats_per_token"].get(split),
               **latent_spectrum((mu - m) / s, logvar.exp() / s ** 2, seed=0 if args.seed is None else args.seed)}
        run.save_json("spectrum.json", res)
        run.finish("ok", **res)
    except BaseException as e:
        run.finish("failed", error=repr(e))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
