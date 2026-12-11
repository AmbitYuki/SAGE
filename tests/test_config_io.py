import pytest

from sage.config import SAGEConfig
from sage.config_io import apply_overrides, diff_config, dump_yaml, load_config


def test_overrides_are_typed_and_nested():
    cfg = apply_overrides(SAGEConfig(), ["planner.cfg_weight=2.5", "ablation.region=isotropic", "encoder.use_memory=false", "encoder.link_dropout=[0.1,0.4]"])
    assert cfg.planner.cfg_weight == 2.5 and cfg.ablation.region == "isotropic"
    assert cfg.encoder.use_memory is False and cfg.encoder.link_dropout == (0.1, 0.4)


def test_unknown_keys_raise():
    with pytest.raises(KeyError):
        apply_overrides(SAGEConfig(), ["planner.not_a_field=1"])
    with pytest.raises(KeyError):
        apply_overrides(SAGEConfig(), ["nosection.x=1"])
    with pytest.raises(ValueError):
        apply_overrides(SAGEConfig(), ["planner.cfg_weight"])


def test_yaml_roundtrip_and_diff(tmp_path):
    cfg = SAGEConfig.tiny()
    path = tmp_path / "c.yaml"
    dump_yaml(cfg, str(path))
    back = load_config(str(path))
    assert back.encoder.d_model == cfg.encoder.d_model and back.planner.horizon == cfg.planner.horizon
    d = diff_config(cfg)
    assert d["encoder.d_model"] == cfg.encoder.d_model and "planner.cfg_weight" not in d


def test_partial_file_merges_into_preset(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text("planner:\n  horizon: 24\nshift:\n  kind: speed\n")
    cfg = load_config(str(path), preset="tiny")
    assert cfg.planner.horizon == 24 and cfg.shift.kind == "speed" and cfg.encoder.d_model == SAGEConfig.tiny().encoder.d_model
