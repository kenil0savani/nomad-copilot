"""End-to-end smoke test on small fake files (PCA features, one seed)."""
import pandas as pd
import pytest

from nomad_copilot.config import deep_update
from nomad_copilot.experiment import run_experiment


def test_full_pipeline_runs(cfg, tmp_path):
    c = deep_update(cfg, {"experiment": {"seeds": [0], "out_dir": str(tmp_path), "save_arrays_seeds": [0]}})
    df = run_experiment(c)
    assert {"baseline", "NOMAD", "NOMADs", "NOMADo"} <= set(df["model"])
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "stream_seed_0.npz").exists()
    for col in ["f1", "far", "pr_auc", "far_after_drift", "episodes_detected"]:
        assert col in df.columns
    assert df["f1"].between(0, 1).all()
    assert pd.read_csv(tmp_path / "metrics_per_seed.csv").shape[0] == len(df)


def test_resume_keeps_finished_seeds_and_checks_the_settings(cfg, tmp_path):
    c = deep_update(cfg, {"experiment": {"seeds": [0], "out_dir": str(tmp_path), "save_arrays_seeds": []}})
    first = run_experiment(c)
    again = run_experiment(c, resume=True)      # nothing left to do
    assert len(again) == len(first) and list(again["f1"]) == pytest.approx(list(first["f1"]))
    with pytest.raises(SystemExit):
        run_experiment(deep_update(c, {"burst": {"window": 10}}), resume=True)
