"""Regression checks for the TV3/TV4 evaluation handoff."""
import json

import pytest

from rgmfa.engine import evaluator as E


@pytest.mark.parametrize("existing", ["eval_val_conditions.csv", "eval_val_per_class.csv",
                                      "predictions_val.npz", ".eval_val.lock"])
def test_existing_artifact_is_rejected_before_loading_weights(tmp_path, monkeypatch, existing):
    run = tmp_path / "B0_seed42"
    run.mkdir()
    (run / existing).write_bytes(b"preserve")

    def unexpected_load(*args):
        pytest.fail("An existing output must be detected before checkpoint loading or inference")

    monkeypatch.setattr(E, "load_checkpoint", unexpected_load)
    with pytest.raises(FileExistsError):
        E.evaluate(run)
    assert (run / existing).read_bytes() == b"preserve"


@pytest.mark.parametrize("dirty", [True, False])
def test_evaluation_uses_shared_code_dirty_rule(tmp_path, monkeypatch, dirty):
    from rgmfa.utils import runlog

    monkeypatch.setattr(runlog, "git_dirty", lambda: dirty)
    run = tmp_path / "TV4_smoke"
    E.evaluate(run, predictions_path=E.REPO / "examples/tv4/predictions.csv",
               classes_path=E.REPO / "examples/tv4/classes.txt", allow_partial=True,
               data_kind="synthetic_smoke")
    report = json.loads((run / "eval_val.json").read_text())
    assert report["metadata"]["code_dirty"] is dirty
