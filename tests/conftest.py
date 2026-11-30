import yaml


def demo_config(project):
    """Baseline config pointed at the synthetic demo data (baseline.yaml targets the real data)."""
    config = yaml.safe_load((project / "configs/baseline.yaml").read_text())
    config["data"]["target_column"] = "target"
    config["data"]["features"] = ["f0", "f1", "f2", "f3", "category"]
    config["split"]["n_splits"] = 3
    return config
