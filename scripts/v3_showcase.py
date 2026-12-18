"""v3 -- showcase samples for the thesis figure: chosen classes x fixed initial noise, at one or more CFG scales.

Sample (class c, k) starts from initial noise index c * 1000 + k (base seed sample.noise_seed), so every checkpoint
and scale sees the same x0 for the same (c, k): a figure can be redrawn from a later checkpoint with identical noise.
The DiT (EMA), tokenizer check, sampler and guidance are those of `v3_evaluate.py generate`.

Outputs  <out>/cfg<scale>/c<class:03d>_k<k:02d>.png, and <out>/showcase.json (setting; identical for every shard)

Example
  python scripts/v3_showcase.py <configs...> --arm T-vfall --dit-run runs/.../dit/T-vfall_xl_b1024 --ckpt 700000 \
      --tokenizer runs/.../tok/T-vfall/tokenizer_gan.pt --classes 88 207 360 --per-class 16 --cfg-scales 4 1.5 --out DIR
"""
from __future__ import annotations

import _common  # noqa: I001

import json
import os
from pathlib import Path

import torch
from PIL import Image

import _v3
import v3_evaluate as ev
from rwvae import evaluation, generation, runtime


def build_parser():
    p = _common.make_parser("Showcase samples: chosen classes x fixed initial noise.")
    _v3.add_arm_arg(p)
    p.add_argument("--tokenizer", default=None, help="tokenizer.pt (default: the arm's tok run)")
    p.add_argument("--dit-run", required=True, help="DiT run directory")
    p.add_argument("--ckpt", default="latest", help="checkpoint step or 'latest'")
    p.add_argument("--classes", type=int, nargs="+", required=True, help="ImageNet class indices")
    p.add_argument("--per-class", type=int, default=16, help="samples per class (k = 0 .. per_class - 1)")
    p.add_argument("--cfg-scales", type=float, nargs="+", default=[4.0])
    p.add_argument("--cfg-interval-start", type=float, default=None,
                   help="no guidance for t below this (t = 0 is noise); default sample.cfg_interval_start")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.repa, args.weights = False, "ema"                       # what ev._Generator reads besides the above
    cfg = _v3.apply_arm(_common.load_cfg(args), args.arm)
    s = cfg["sample"]
    start = float(args.cfg_interval_start if args.cfg_interval_start is not None else s.get("cfg_interval_start", 0.0))
    out = Path(args.out)
    device = runtime.select_device(args.device)
    _common.set_tf32(False)
    gen = ev._Generator(cfg, args, device)
    norm = gen.info["normalisation"]
    setting = {"arm": args.arm, "dit_run": str(gen.dit_run), "step": gen.step, "tokenizer": args.tokenizer,
               "weights": "ema", "cfg_interval_start": start, "noise_seed": int(s["noise_seed"]),
               "noise_index": "class * 1000 + k", "per_class": args.per_class}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"showcase.json.{os.getpid()}"
    tmp.write_text(json.dumps(setting, indent=2), encoding="utf-8")
    os.replace(tmp, out / "showcase.json")
    for scale in args.cfg_scales:
        net = ev.AllChannelCFG(gen.model, scale, gen.num_classes, start).eval()
        d = out / f"cfg{scale:g}"
        d.mkdir(exist_ok=True)
        for c in args.classes:
            ks = list(range(args.per_class))
            z = generation.sample_latents(net, gen.sample_fn, torch.full((len(ks),), c, dtype=torch.int64),
                                          [c * 1000 + k for k in ks], base_seed=int(s["noise_seed"]),
                                          batch_size=len(ks), device=device,
                                          latent_shape=gen.info["data"]["latent_shape"],
                                          mixed_precision=s.get("mixed_precision", "bf16"))
            with torch.no_grad():
                u8 = evaluation.to_uint8(gen.tok.decode(
                    generation.denormalize(z, norm["mean"], norm["std"]).to(device))).cpu()
            for k in ks:
                Image.fromarray(u8[k].permute(1, 2, 0).numpy()).save(d / f"c{c:03d}_k{k:02d}.png")
            print(f"cfg {scale:g} class {c}: {len(ks)} samples", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
