"""Predict cis contact maps for one benchmark example or genomic interval."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_model(path, device):
    from epifold.model.models import EpiFoldModel

    config_path = path / "config.json" if path.is_dir() else path
    weights_path = config_path.with_name(config_path.name.removesuffix("config.json") + "weights.pt")
    config = json.loads(config_path.read_text())
    model = EpiFoldModel(**config["model_params"])
    model.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    return model.eval().to(device), config


def load_checkpoint(path, device):
    from epifold.lighting import EpiFoldLightning

    trained = EpiFoldLightning.load_from_checkpoint(path, map_location="cpu")
    data = trained.data_params
    config = {
        "genome": data.get("genome", "hg38"),
        "model_params": trained.hparams["model_params"],
        "bigwigs": data.get("bw_files") or [],
        "bw_transforms": data.get("bw_transforms"),
        "cnv_required": bool(data.get("cnv_file")),
        "cnv_log_transform": data.get("cnv_log_transform", True),
        "aux_required": bool(data.get("orca_aux_features_file")),
    }
    return trained.model.eval().to(device), config


def interval_input(config, chrom, start, end, bigwigs, aux_bed, aux_features, cnv=None):
    from epifold.data.sources import (
        BigWigFeatureSource,
        CNVFeatureSource,
        OrcaAuxFeatureSource,
        SequenceFeatureSource,
    )

    params = config["model_params"]
    if (
        not chrom.startswith("chr")
        or start < 0
        or end - start != params["input_seq_len"]
    ):
        raise ValueError(
            f"Expected a chr-prefixed, nonnegative interval of {params['input_seq_len']} bp"
        )
    if len(bigwigs) != len(config["bigwigs"]):
        raise ValueError(f"Expected these ordered bigWig inputs: {config['bigwigs']}")
    aux_required = config.get("aux_required", bool(config.get("aux_channels")))
    if bool(cnv) != config.get("cnv_required", False):
        raise ValueError("Provide --cnv for models trained with a CNV input")
    if (aux_bed is not None, aux_features is not None) != (aux_required, aux_required):
        raise ValueError(
            "Provide both Orca auxiliary files for models with auxiliary channels"
        )
    sources = [SequenceFeatureSource(config["genome"])]
    if bigwigs:
        sources.append(BigWigFeatureSource(bigwigs, config["bw_transforms"]))
    if cnv:
        sources.append(CNVFeatureSource(cnv, log_transform=config["cnv_log_transform"]))
    if aux_features:
        if (
            "aux_channels" in config
            and Path(aux_features).read_text().splitlines() != config["aux_channels"]
        ):
            raise ValueError(
                "Auxiliary feature names or order differ from the model configuration"
            )
        sources.append(OrcaAuxFeatureSource(aux_bed, aux_features))
    return np.concatenate([source.fetch(chrom, start, end) for source in sources])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument(
        "--checkpoint", type=Path, help="Cis Lightning checkpoint from training"
    )
    weights.add_argument(
        "--model", type=Path, help="Model directory or downloaded *.config.json beside its *.weights.pt"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input", type=Path, help="Preprocessed channels × bp NPY, or NPZ with an array named x"
    )
    group.add_argument(
        "--region",
        nargs=3,
        metavar=("CHROM", "START", "END"),
        help="Zero-based half-open interval",
    )
    parser.add_argument(
        "--bigwig", nargs="+", default=[], help="Ordered bigWig paths from config.json"
    )
    parser.add_argument("--cnv", help="ASCAT segmentation file for CNV-trained models")
    parser.add_argument("--aux-bed")
    parser.add_argument("--aux-features")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output NPY array (tasks, bins, bins)",
    )
    args = parser.parse_args()
    if args.checkpoint:
        model, config = load_checkpoint(args.checkpoint, args.device)
    else:
        model, config = load_model(args.model, args.device)
    if args.input:
        if args.bigwig or args.aux_bed or args.aux_features or args.cnv:
            parser.error("Track arguments require --region")
        x = np.load(args.input, allow_pickle=False)
        if isinstance(x, np.lib.npyio.NpzFile):
            with x as archive:
                x = archive["x"]
    else:
        chrom, start, end = args.region
        x = interval_input(
            config,
            chrom,
            int(start),
            int(end),
            args.bigwig,
            args.aux_bed,
            args.aux_features,
            args.cnv,
        )
    params = config["model_params"]
    expected = (params["input_channels"], params["input_seq_len"])
    if x.shape != expected or not np.isfinite(x).all():
        raise ValueError(f"Expected finite input of shape {expected}, got {x.shape}")
    with torch.inference_mode():
        prediction = model(
            torch.as_tensor(x, dtype=torch.float32, device=args.device).unsqueeze(0)
        )
        if isinstance(prediction, tuple):
            prediction = prediction[0]
        prediction = prediction[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.save(stream, prediction.cpu().numpy())


if __name__ == "__main__":
    main()
