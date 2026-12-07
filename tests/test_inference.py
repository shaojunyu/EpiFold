import json

import numpy as np
import pytest
import torch

from epifold import inference


class MapModel(torch.nn.Module):
    def forward(self, x):
        return x[:, :, :, None] * x[:, :, None, :], None


def test_array_prediction():
    config = {"model_params": {"input_channels": 1, "input_seq_len": 2}}
    predictor = inference.Predictor(MapModel(), config, "cpu")
    x = np.array([[1, 2]], dtype=np.float32)
    np.testing.assert_array_equal(predictor.predict(x), [[[1, 2], [2, 4]]])
    np.testing.assert_array_equal(predictor.predict(x[:, ::-1]), [[[4, 2], [2, 1]]])
    x.setflags(write=False)
    np.testing.assert_array_equal(predictor.predict(x), [[[1, 2], [2, 4]]])
    for invalid in (x.T, np.array([[1, np.nan]])):
        with pytest.raises(ValueError, match="finite input of shape"):
            predictor.predict(invalid)


def test_release_region_reuses_ordered_sources(tmp_path, monkeypatch):
    (tmp_path / "catalog.json").write_text(json.dumps({"demo": {"track_directory": "tracks/hff"}}))
    config = {"bigwigs": ["b.bw", "a.bw"], "model_params": {"input_seq_len": 2, "input_channels": 1}}
    monkeypatch.setattr(inference, "load_model", lambda path, device: (MapModel(), config))
    calls = []

    class Source:
        def fetch(self, chrom, start, end):
            return np.array([[start, end]])

    def sources(config, **files):
        calls.append(files)
        return [Source()]

    monkeypatch.setattr(inference, "_sources", sources)
    predictor = inference.Predictor.from_release(tmp_path, "demo")
    np.testing.assert_array_equal(predictor.predict_region("chr1", 0, 2), [[[0, 0], [0, 4]]])
    predictor.predict_region("chr1", 2, 4)
    assert len(calls) == 1
    assert calls[0]["bigwigs"] == [str(tmp_path / "tracks/hff" / f) for f in ("b.bw", "a.bw")]
    assert calls[0]["fasta"] == tmp_path / "reference/hg38/hg38.fa"
    with pytest.raises(ValueError, match="chr-prefixed"):
        predictor.predict_region("1", 0, 2)
