"""Exercise CSV parsing, single and batch inference on genuine official events."""

import numpy as np

from src.data_loader import FEATURES, load_data
from src.predict import (
    export_predictions,
    load_model,
    predict_batch,
    predict_event,
    read_uploaded_csv,
)
from src.utils import ROOT


def main() -> None:
    """Create an ignored real-data batch and assert inference consistency."""
    frame, _ = load_data(1000)
    inputs = frame.head(10)[FEATURES]
    parsed = read_uploaded_csv(inputs.to_csv(index=False).encode())
    bundle = load_model()
    result = predict_batch(parsed, bundle)
    single = predict_event(parsed.iloc[0].to_dict(), bundle)
    np.testing.assert_allclose(single["signal_score"], result.iloc[0].signal_score, atol=1e-12)
    assert result.signal_score.between(0, 1).all()
    directory = ROOT / "data/processed"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "verification_events.csv").write_text(inputs.to_csv(index=False))
    (directory / "verification_predictions.csv").write_text(export_predictions(result))
    print(
        f"PASS: {len(result)} real official events parsed and classified; "
        f"class counts {result.prediction.value_counts().to_dict()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
