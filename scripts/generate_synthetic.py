import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.lab5_config import Lab5Config
from src.generator import compare_to_reference, generate, save_generation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="generator_config.json")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = Lab5Config.model_validate_json(config_path.read_text(encoding="utf-8"))

    frame, digest = save_generation(config)

    metric_frames = []
    for mode in ("similar", "random"):
        comparison_config = config.model_copy(
            update={"mode": mode, "anomaly_fraction": 0.0}
        )
        comparison_frame = generate(comparison_config)
        mode_metrics = compare_to_reference(
            comparison_frame, config.reference_params_path
        )
        mode_metrics.insert(0, "mode", mode)
        metric_frames.append(mode_metrics)

    import pandas as pd
    out_dir = Path("reports/LAB5")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(metric_frames, ignore_index=True).to_csv(
        out_dir / "synthetic_metrics.csv", index=False
    )
    print(f"rows={len(frame)} columns={len(frame.columns)} sha256={digest}")


if __name__ == "__main__":
    main()
