# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Movement-independent arousal decoding from population spiking.

Modules
  session     binned-session format, loading, rebinning, epochs
  io.ibl      IBL Brain-Wide Map (public AWS bucket) -> binned sessions
  io.allen_vbn  Allen Visual Behavior Neuropixels -> binned sessions
  io.nwb      any NWB file -> binned sessions
  ridge       time-block cross-validated ridge decoder and shift null
  baseline    Layer 1: pupil decoding per region
  movement    Layer 2: the same after movement is removed
  stats       mouse-level statistics
  benchmark   per-region share of pupil coding that disappears with movement removal
  estimators  scikit-learn style classes for array users
  reference   the original pilot implementation
"""
__version__ = "0.1.0"

from .baseline import BaselineConfig, L1Config  # noqa: F401
from .movement import L2Config, MovementConfig  # noqa: F401
from .session import from_arrays, load_binned, save_binned  # noqa: F401
