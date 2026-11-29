"""v3 -- wrap an official LightningDiT checkpoint as a DiT run of the VA-VAE arm (evaluation-protocol check).

hustvl/lightningdit-xl-imagenet256-{64ep,800ep} were trained on the same VA-VAE (init.ckpt) with the official
latent statistics (latents_stats.pt). This writes <out>/{config.yaml, v3.json, checkpoints/<step>.pt} as
v3_train_dit would, so `v3_evaluate.py generate --arm VA-VAE --dit-run <out>` samples, decodes and scores it with
exactly our protocol; reproducing the paper's FID-50K (64ep: 5.14 / 2.11 with CFG 10; 800ep: 2.17 / 1.35 with
CFG 6.7, ADM evaluator; their CFG guides 3 channels -> --cfg-channels 3) then checks that protocol.

  config.yaml          the merged config with dit.model_type = --model-type (the official XL/1 recipe otherwise
                       matches configs/baseline_common.yaml: SwiGLU, RoPE, RMSNorm, no QK-norm, label dropout 0.1)
  v3.json              tokenizer = init.ckpt (+ sha256), normalisation = latents_stats.pt (multiplier 1.0)
  checkpoints/<step>   {"ema": the official EMA weights}, checked by a strict load into the built model

Example  python scripts/v3_import_official_dit.py <configs...> --ckpt lightningdit-xl-imagenet256-64ep.pt \
             --stats latents_stats.pt --step 80000 --out runs/imagenet256_v3/dit/official_xl_64ep
"""
from __future__ import annotations

import _common  # noqa: I001

import argparse
from pathlib import Path

import torch

import _v3
from rwvae import runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    runtime.add_common_args(parser)
    parser.add_argument("--ckpt", required=True, help="official LightningDiT checkpoint (.pt)")
    parser.add_argument("--stats", required=True, help="official latents_stats.pt ({mean, std} [1, C, 1, 1])")
    parser.add_argument("--step", type=int, required=True, help="training step to file the checkpoint under")
    parser.add_argument("--model-type", default="LightningDiT-XL/1")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.out is None:
        raise ValueError("--out is required")
    cfg = _v3.apply_arm(_common.load_cfg(args), "VA-VAE")
    cfg["dit"]["model_type"] = args.model_type
    out_dir = Path(args.out)
    run = _common.open_run(__file__, cfg, out_dir, args)
    try:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        sd = ck["ema"] if "ema" in ck else ck
        sd = {k.removeprefix("module."): v for k, v in sd.items()}
        stats = torch.load(args.stats, map_location="cpu", weights_only=True)
        mean, std = stats["mean"].flatten(), stats["std"].flatten()
        C = int(cfg["dit"]["in_channels"])
        if mean.numel() != C or std.numel() != C:
            raise ValueError(f"latent stats have {mean.numel()} / {std.numel()} channels, the DiT {C}")
        model = _common.build_dit(cfg, num_classes=int(cfg["dataset"]["num_classes"]))
        model.load_state_dict(sd, strict=True)          # architecture check: every key and shape must match
        tok = _common.resolve(cfg["init"]["ckpt"])
        size = int(cfg["dit"]["input_size"])
        info = {"arm": "VA-VAE", "repa": None, "official": True, "source_ckpt": str(Path(args.ckpt).resolve()),
                "source_ckpt_sha256": runtime.sha256_file(args.ckpt), "tokenizer": str(tok),
                "tokenizer_sha256": runtime.sha256_file(tok),
                "normalisation": {"mean": mean.double().tolist(), "std": std.double().tolist(), "latent_multiplier": 1.0},
                "data": {"split": "official", "num_classes": int(cfg["dataset"]["num_classes"]),
                         "latent_shape": [C, size, size]}}
        run.save_json("v3.json", info)
        (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        torch.save({"ema": model.state_dict()}, out_dir / "checkpoints" / f"{args.step:07d}.pt")
        run.logger.info("imported %s (%d tensors) as step %d of %s", args.ckpt, len(sd), args.step, out_dir)
        run.finish("ok", step=args.step, tensors=len(sd))
    except BaseException as err:
        run.finish("failed", error=repr(err))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
