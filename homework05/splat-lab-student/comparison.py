"""Validate that the three measured 2D runs answer the same comparison."""

import json


def verify_matched_runs(outputs, *, steps, seed):
    """Reject mixed notebook runs before displaying the comparison table."""
    configs = {}
    results = {}
    for arm in ("fixed-small", "adaptive", "fixed-dense"):
        try:
            folder = outputs[arm]
            configs[arm] = json.loads((folder / "config.json").read_text())
            results[arm] = json.loads((folder / "result.json").read_text())
        except (KeyError, FileNotFoundError) as exc:
            raise ValueError(f"Missing {arm} output. Rerun {arm}.") from exc
        for key, expected in (("steps", steps), ("seed", seed)):
            actual = configs[arm][key]
            if actual != expected:
                raise ValueError(
                    f"{arm} used {key}={actual}, expected {expected}. "
                    f"Rerun {arm} with the current settings."
                )

    baseline = configs["fixed-small"]
    for arm in ("adaptive", "fixed-dense"):
        if configs[arm]["rates"] != baseline["rates"]:
            raise ValueError(
                f"Learning rates differ. Rerun {arm} with the baseline rates."
            )
        if results[arm]["resets"] != results["fixed-small"]["resets"]:
            raise ValueError(
                f"Reset steps differ. Rerun {arm} with the baseline schedule."
            )
    if configs["adaptive"]["start_hash"] != baseline["start_hash"]:
        raise ValueError(
            "Sparse starts differ. Rerun adaptive from the fixed-small start."
        )
