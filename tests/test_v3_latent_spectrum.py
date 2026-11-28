"""Unit tests of scripts/v3_latent_spectrum.py on synthetic latents (no caches)."""
import numpy as np
import torch
import torch.nn.functional as F

import v3_latent_spectrum as spec


def test_gauss_velocity_mse_closed_form_and_concavity():
    assert np.allclose(spec.gauss_velocity_mse([1.0], [0.0, 0.5, 1.0]), [1.0, 2.0, 1.0])
    assert np.allclose(spec.gauss_velocity_mse([0.0], [0.0, 0.5, 0.9]), 0.0)
    # concave in lam: at fixed total variance a flat spectrum has the highest loss
    assert spec.gauss_velocity_mse([1.0, 1.0], [0.5])[0] > spec.gauss_velocity_mse([1.9, 0.1], [0.5])[0]


def test_white_latent_matches_the_white_reference():
    x = torch.randn(1024, 8, 16, 16, generator=torch.Generator().manual_seed(1))
    r = spec.latent_spectrum(x, torch.zeros_like(x))
    assert abs(r["white_reference"] - 1.742) < 0.01 and abs(r["proxy_mse"] - r["white_reference"]) < 0.05
    assert abs(r["lag1"]) < 0.02 and abs(r["hi_freq_power"] - 207 / 256) < 0.02
    assert r["channel_pr"] > 7.5 and r["noise_floor"] == 0.0


def test_smooth_latent_is_easier_and_posterior_noise_sets_a_floor():
    white = torch.randn(512, 8, 16, 16, generator=torch.Generator().manual_seed(2))
    smooth = F.avg_pool2d(F.pad(white, (2, 2, 2, 2), mode="circular"), 5, stride=1)
    smooth = smooth / smooth.std(dim=(0, 2, 3), keepdim=True)
    r = spec.latent_spectrum(smooth, torch.zeros_like(smooth))
    assert r["proxy_mse"] < 1.0 and r["lag1"] > 0.6 and r["hi_freq_power"] < 0.2
    noise = spec.latent_spectrum(torch.zeros_like(white), torch.ones_like(white))     # pure posterior noise
    assert abs(noise["noise_floor"] - noise["white_reference"]) < 1e-9 and noise["noise_frac_mean"] == 1.0
