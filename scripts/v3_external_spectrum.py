"""v3 -- the spectrum diagnostic of v3_latent_spectrum.py for any LightningDiT / LDM tokenizer checkpoint.

Encodes the v3_eval.analysis_images evenly spaced rows of v3_eval.split directly with the checkpoint (no posterior
cache, no DiT; the rows are the ones v3_latent_spectrum.py reads from an arm's cache). As in the cache pipeline:
  rate_nats_per_token  E over tokens of sum_c KL(N(mu, exp(logvar)) || N(0, 1)) on the raw posterior
  standardisation      per channel, m = E[mu], s^2 = E[mu^2 + exp(logvar)] - m^2, here from the same images
then latent_spectrum() (one posterior sample; lag1, hi_freq_power, channel_pr, proxy_mse = linear-denoiser floor).
Used to test the floor on the VA-VAE experimental variants (hustvl/va-vae-imagenet256-experimental-variants),
whose generation FID the VA-VAE paper reports at LightningDiT-B/L/XL.
-> <run_root>/<name>/spectrum_external/<name>/spectrum.json

Example  OMP_NUM_THREADS=32 python scripts/v3_external_spectrum.py <configs...> --device cpu \
             --ckpt ~/assets/checkpoints/vavae_variants/ldm-imagenet256-f16d64-50ep.ckpt --embed-dim 64 --name ldm-f16d64
"""
from __future__ import annotations

import _common  # noqa: I001

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rwvae import datasets, integration
from v3_latent_spectrum import latent_spectrum


def build_parser():
    parser = _common.make_parser("Spatial-spectrum diagnostic of an external tokenizer checkpoint on val images.")
    parser.add_argument("--ckpt", required=True, help="LightningDiT AutoencoderKL checkpoint (.ckpt / .pt)")
    parser.add_argument("--embed-dim", type=int, required=True, help="latent channels (16 / 32 / 64)")
    parser.add_argument("--name", required=True, help="label, also the output directory name")
    parser.add_argument("--batch-size", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = _common.load_cfg(args)
    out_dir = Path(args.out) if args.out else _common.stage_dir(cfg, "spectrum_external", args.name)
    run = _common.open_run(__file__, cfg, out_dir, args)
    try:
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                              else "cpu" if args.device == "auto" else args.device)
        tok = integration.FrozenTokenizer.from_checkpoint(_common.resolve(Path(args.ckpt).expanduser()),
                                                         embed_dim=args.embed_dim, device=device)
        manifest = _common.load_manifest(cfg)
        split = cfg["v3_eval"]["split"]
        total = manifest.split_size(split)
        n = min(int(cfg["v3_eval"]["analysis_images"]), total)
        rows = np.linspace(0, total - 1, n).round().astype(int).tolist()
        ds = datasets.ManifestImageDataset(manifest, split, image_size=int(cfg["dataset"]["image_size"]), indices=rows)
        mus, logvars = [], []
        for images, _, _ in DataLoader(ds, batch_size=args.batch_size, num_workers=4):
            mu, logvar = tok.encode_moments(images.to(device))
            mus.append(mu.double().cpu())
            logvars.append(logvar.double().cpu())
        mu, logvar = torch.cat(mus), torch.cat(logvars)
        var = logvar.exp()
        rate = float((0.5 * (mu ** 2 + var - 1 - logvar)).sum(1).mean())
        m = mu.mean((0, 2, 3), keepdim=True)
        s = ((mu ** 2 + var).mean((0, 2, 3), keepdim=True) - m ** 2).sqrt()
        res = {"name": args.name, "checkpoint": str(args.ckpt), "embed_dim": args.embed_dim, "split": split,
               "rate_nats_per_token": rate, "tokenizer_meta": tok.meta,
               **latent_spectrum((mu - m) / s, var / s ** 2, seed=0 if args.seed is None else args.seed)}
        run.save_json("spectrum.json", res)
        run.finish("ok", **{k: v for k, v in res.items() if k != "tokenizer_meta"})
    except BaseException as e:
        run.finish("failed", error=repr(e))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
