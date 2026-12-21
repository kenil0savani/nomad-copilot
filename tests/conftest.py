import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nomad_copilot.config import load_config  # noqa: E402

FAKE_OVERRIDES = {
    "data": {"max_rows_per_new_device": 1000, "attack_bank_size": 500},
    "stream": {"warmup_rows": 200, "episode_len": [100, 300], "chunk_rows": 50},
    "features": {"method": "pca"},
    "detector": {"adwin_min_window": 50, "buffer_update_size": 100, "buffer_max": 300, "batch_size": 128},
}


@pytest.fixture(scope="session")
def fake_dir(tmp_path_factory):
    import make_fake_data
    out = tmp_path_factory.mktemp("nbaiot_fake")
    make_fake_data.main(str(out), scale_rows=0.3, seed=1)
    return out


@pytest.fixture(scope="session")
def cfg(fake_dir):
    return load_config(ROOT / "configs" / "default.yaml",
                       {**FAKE_OVERRIDES, "data": {**FAKE_OVERRIDES["data"], "dir": str(fake_dir)}})


@pytest.fixture
def dcfg(cfg):
    return dict(cfg["detector"])


@pytest.fixture
def gauss():
    rng = np.random.default_rng(0)
    return rng.normal(size=(3000, 8)).astype(np.float32)
