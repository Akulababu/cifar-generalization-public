"""Opt-in paired pilot addon: explicit CPU RNGs and observable crop/flip inputs.

ColorJitter sampling follows torchvision (uniform factors, random operation order)
using explicit generators; functional operators never consume the global RNG.
No formal training, data download, test access, or checkpoint selection lives here.
"""
import hashlib
import json
import math

import torch
from torchvision.transforms import functional as F

from .models import build_model

VERSION = "paired-pilot-v1"
STREAMS = ("initialization", "shuffle", "loader", "geometry", "color")


def stream_seed(seed, domain, *coordinates):
    if domain not in STREAMS:
        raise ValueError("unknown RNG domain")
    payload = json.dumps([VERSION, seed, domain, *coordinates], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") % (2**63)


def generator(seed, domain, *coordinates):
    return torch.Generator(device="cpu").manual_seed(stream_seed(seed, domain, *coordinates))


def initialized_model(name, seed):
    # Constructors consume only CPU RNG; preserve caller state, including CUDA.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator(seed, "initialization").get_state())
        return build_model(name)


def validate_spec(spec):
    if not isinstance(spec, dict) or set(spec) != {"version", "padding", "flip_probability", "color_jitter"}:
        raise ValueError("paired augmentation requires an exact versioned spec")
    if spec["version"] != VERSION or type(spec["padding"]) is not int or spec["padding"] != 4 or spec["flip_probability"] != 0.5:
        raise ValueError("pilot geometry must be zero padding4, random32 crop, flip0.5")
    color = spec["color_jitter"]
    if not isinstance(color, dict) or set(color) != {"brightness", "contrast", "saturation", "hue"}:
        raise ValueError("all four ColorJitter strengths must be explicit")
    for key, limit in (("brightness", 1), ("contrast", 1), ("saturation", 1), ("hue", 0.5)):
        value = color[key]
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= limit:
            raise ValueError(f"invalid ColorJitter {key}")


class PairedAugmentation:
    def __init__(self, seed, policy, spec, trace):
        validate_spec(spec)
        if policy not in ("baseline", "color_jitter"):
            raise ValueError("unknown policy")
        self.seed, self.policy, self.spec, self.trace = seed, policy, spec, trace

    def parameters(self, epoch, sample_id):
        geometry = generator(self.seed, "geometry", epoch, sample_id)
        top, left = torch.randint(0, 9, (2,), generator=geometry).tolist()
        flip = bool(torch.rand((), generator=geometry) < 0.5)
        shared = {"top": top, "left": left, "height": 32, "width": 32, "padding": 4, "flip": flip}
        color = None
        if self.policy == "color_jitter":
            rng = generator(self.seed, "color", epoch, sample_id)
            order = torch.randperm(4, generator=rng).tolist()
            factors = {}
            for name in ("brightness", "contrast", "saturation", "hue"):
                strength = self.spec["color_jitter"][name]
                low, high = (-strength, strength) if name == "hue" else (max(0, 1-strength), 1+strength)
                factors[name] = float(torch.empty(()).uniform_(low, high, generator=rng))
            color = {"order": order, **factors}
        return shared, color

    @staticmethod
    def geometry(image, parameters):
        image = F.pad(image, [parameters["padding"]] * 4, fill=0, padding_mode="constant")
        image = F.crop(image, parameters["top"], parameters["left"], 32, 32)
        return F.hflip(image) if parameters["flip"] else image

    def batch(self, images, ids, epoch, step):
        if len(ids) != len(images) or len(images) == 0:
            raise ValueError("augmentation requires one sample ID per image")
        if images.dtype != torch.float32 or images.shape[1:] != (3, 32, 32) or not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError("augmentation requires unnormalized finite RGB float32 [0,1]")
        outputs, records = [], []
        for image, sample_id in zip(images, ids):
            shared, color = self.parameters(epoch, sample_id)
            image = self.geometry(image, shared)
            geometry_hash = hashlib.sha256(image.contiguous().numpy().tobytes()).hexdigest()
            if color is not None:
                operations = [(F.adjust_brightness, "brightness"), (F.adjust_contrast, "contrast"),
                              (F.adjust_saturation, "saturation"), (F.adjust_hue, "hue")]
                for op in color["order"]:
                    function, name = operations[op]
                    image = function(image, color[name])
            # Hue always receives nonnegative data; normalize only after color.
            outputs.append(F.normalize(image, [0.5]*3, [0.5]*3))
            records.append({"sample_id": sample_id, "geometry": shared, "geometry_input_sha256": geometry_hash, "color": color})
        self.trace.write(json.dumps({"step": step, "epoch": epoch, "samples": records}, sort_keys=True) + "\n")
        return torch.stack(outputs)
