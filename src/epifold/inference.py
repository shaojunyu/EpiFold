"""Load cis models and predict contact maps from arrays or genomic intervals."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch


def load_model(path, device):
    from epifold.model.models import EpiFoldModel

    path = Path(path)
    config_path = path / "config.json" if path.is_dir() else path
    weights_path = config_path.with_name(config_path.name.removesuffix("config.json") + "weights.pt")
    config = json.loads(config_path.read_text())
    model = EpiFoldModel(**deepcopy(config["model_params"]))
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


def _sources(config, bigwigs, aux_bed, aux_features, cnv, fasta):
    from epifold.data.sources import (
        BigWigFeatureSource,
        CNVFeatureSource,
        OrcaAuxFeatureSource,
        SequenceFeatureSource,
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
    if fasta is not None and not Path(fasta).is_file():
        raise FileNotFoundError(f"Missing reference FASTA: {fasta}")
    sources = [SequenceFeatureSource(str(fasta) if fasta else config["genome"])]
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
    return sources


def _fetch(config, sources, chrom, start, end):
    params = config["model_params"]
    if (
        not chrom.startswith("chr")
        or start < 0
        or end - start != params["input_seq_len"]
    ):
        raise ValueError(
            f"Expected a chr-prefixed, nonnegative interval of {params['input_seq_len']} bp"
        )
    return np.concatenate([source.fetch(chrom, start, end) for source in sources])


def interval_input(config, chrom, start, end, bigwigs, aux_bed, aux_features, cnv=None, fasta=None):
    sources = _sources(config, bigwigs, aux_bed, aux_features, cnv, fasta)
    return _fetch(config, sources, chrom, start, end)


class Predictor:
    """Reuse a loaded cis model across predictions. Outputs have shape (tasks, bins, bins)."""

    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device
        self._sources = None
        self._region_files = None

    @classmethod
    def from_pretrained(cls, path, device="cpu"):
        return cls(*load_model(path, device), device)

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        return cls(*load_checkpoint(path, device), device)

    @classmethod
    def from_release(cls, directory, name, device="cpu"):
        root = Path(directory).resolve()
        catalog = json.loads((root / "catalog.json").read_text())
        if name not in catalog:
            raise ValueError(f"Unknown model {name!r}. Available models: {', '.join(catalog)}")
        predictor = cls.from_pretrained(root / "models" / name, device)
        tracks = root / catalog[name]["track_directory"]
        prefix = tracks.name + ".hg38.bed.sorted"
        has_aux = bool(predictor.config.get("aux_channels"))
        predictor._region_files = dict(
            bigwigs=[str(tracks / filename) for filename in predictor.config["bigwigs"]],
            aux_bed=tracks / (prefix + ".gz") if has_aux else None,
            aux_features=tracks / (prefix + ".features") if has_aux else None,
            cnv=None,
            fasta=root / "reference/hg38/hg38.fa",
        )
        return predictor

    def predict_region(self, chrom, start, end, *, bigwigs=(), aux_bed=None,
                       aux_features=None, cnv=None, fasta=None):
        """Predict a zero-based half-open interval using model-ordered input channels."""
        if self._region_files is None:
            x = interval_input(self.config, chrom, start, end, bigwigs, aux_bed,
                               aux_features, cnv, fasta)
        else:
            if bigwigs or aux_bed or aux_features or cnv or fasta:
                raise ValueError("A release model uses tracks and FASTA from its data directory")
            if self._sources is None:
                self._sources = _sources(self.config, **self._region_files)
            x = _fetch(self.config, self._sources, chrom, start, end)
        return self.predict(x)

    @torch.inference_mode()
    def predict(self, x):
        """Predict one finite channels-by-base-pairs NumPy array."""
        params = self.config["model_params"]
        expected = (params["input_channels"], params["input_seq_len"])
        if x.shape != expected or not np.isfinite(x).all():
            raise ValueError(f"Expected finite input of shape {expected}, got {x.shape}")
        if not x.flags.writeable or any(stride < 0 for stride in x.strides):
            x = x.copy()
        inputs = torch.as_tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)
        prediction = self.model(inputs)
        if isinstance(prediction, tuple):
            prediction = prediction[0]
        return prediction[0].cpu().numpy()
