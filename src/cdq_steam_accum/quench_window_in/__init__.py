"""CDQ quench window batch ingestion subpackage."""

from cdq_steam_accum.quench_window_in.contracts import (
    BatchIngestError,
    IngestBatch,
    QuenchObservation,
    WindowConfig,
)
from cdq_steam_accum.quench_window_in.service import (
    WindowIngestor,
    generate_synthetic_observations,
)

__all__ = [
    "BatchIngestError",
    "IngestBatch",
    "QuenchObservation",
    "WindowConfig",
    "WindowIngestor",
    "generate_synthetic_observations",
]
