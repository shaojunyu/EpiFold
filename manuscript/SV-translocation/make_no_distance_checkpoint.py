#!/usr/bin/env python3
"""Convert an intra-chrom EpiFold checkpoint to rel_pos_dim=0.

The relative-distance channels are appended after the ordinary pair features.
Dropping those input channels from the first decoder convolution preserves all
other learned weights and produces a strict-load-compatible warm start.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from epifold.lighting import EpiFoldLightning


RELATIVE_WEIGHT = "model.rel_pos_emb.weight"
DECODER_INPUT_WEIGHT = "model.decoder_tower.blocks.0.conv.weight"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
    converted = copy.deepcopy(checkpoint)
    model_params = converted["hyper_parameters"]["model_params"]
    old_rel_pos_dim = int(model_params.get("rel_pos_dim", 0))
    if old_rel_pos_dim <= 0:
        raise ValueError(f"Checkpoint already has rel_pos_dim={old_rel_pos_dim}")

    state = converted["state_dict"]
    relative_weight = state.pop(RELATIVE_WEIGHT)
    if relative_weight.shape[1] != old_rel_pos_dim:
        raise ValueError(
            f"Unexpected relative embedding shape {tuple(relative_weight.shape)}"
        )

    decoder_weight = state[DECODER_INPUT_WEIGHT]
    if decoder_weight.shape[1] <= old_rel_pos_dim:
        raise ValueError(f"Unexpected decoder weight shape {tuple(decoder_weight.shape)}")
    state[DECODER_INPUT_WEIGHT] = decoder_weight[:, :-old_rel_pos_dim].contiguous()
    model_params["rel_pos_dim"] = 0

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, output)

    # A strict reload catches any architecture/state mismatch before training.
    model = EpiFoldLightning.load_from_checkpoint(output, map_location="cpu")
    assert model.model.rel_pos_emb is None
    print(f"old rel_pos_dim: {old_rel_pos_dim}")
    print(f"decoder input channels: {decoder_weight.shape[1]} -> {state[DECODER_INPUT_WEIGHT].shape[1]}")
    print(f"strict-load validation: OK")
    print(f"wrote: {output}")


if __name__ == "__main__":
    main()
