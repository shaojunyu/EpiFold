#!/usr/bin/env python3
"""Add a zero-initialized sixth input channel to an EpiFold checkpoint."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from epifold.lighting import EpiFoldLightning


STEM_WEIGHT = "model.seq_encoder.blocks.0.conv.weight"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
    converted = copy.deepcopy(checkpoint)
    state = converted["state_dict"]
    old_weight = state[STEM_WEIGHT]
    if old_weight.shape[1] != 5:
        raise ValueError(f"Expected five original input channels, got {old_weight.shape[1]}")
    new_channel = torch.zeros_like(old_weight[:, :1, :])
    state[STEM_WEIGHT] = torch.cat((old_weight, new_channel), dim=1).contiguous()
    converted["hyper_parameters"]["model_params"]["input_channels"] = 6

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, output)
    model = EpiFoldLightning.load_from_checkpoint(output, map_location="cpu")
    assert model.model.seq_encoder.blocks[0].conv.weight.shape[1] == 6
    print(f"stem input channels: 5 -> 6")
    print("new peak-channel weights: zero (initial prediction is unchanged)")
    print("strict-load validation: OK")
    print(f"wrote: {output}")


if __name__ == "__main__":
    main()
