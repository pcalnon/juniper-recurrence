"""juniper-recurrence-model — the model-specific core for the juniper-recurrence app.

The selected model is **P3-C (LMU + Approach-C)**: a closed-form, variable-Δt Legendre
Memory Unit discretisation (C1-clean, irregular-Δt-native). This package ships the Δt-native
memory unit (:class:`VariableStepLMUMemory`), the fixed-order LMU regressor
(:class:`LMURegressor`) implementing juniper-model-core's ``TrainableModel`` interface, and a
lean loader (:func:`load_sequence_npz`) for the WS-1 3-D sequence NPZ contract.

See the design of record ``notes/JUNIPER_RECURRENCE_MODEL_DETAILED_DESIGN_2026-06-14.md`` and
the WS-4 build plan ``notes/JUNIPER_RECURRENCE_WS4_MODEL_BUILD_PLAN_2026-06-15.md`` (juniper-ml).
"""

import logging

from juniper_recurrence_model._readout_mlp import MLPReadout, MLPReadoutSpec
from juniper_recurrence_model._version import __version__
from juniper_recurrence_model.data import SequenceData, load_sequence_npz, sequence_data_from_arrays
from juniper_recurrence_model.model import LMURegressor, LMUSerializer
from juniper_recurrence_model.readouts import LinearReadout, LinearReadoutSpec, Readout, ReadoutSpec, RFFReadout, RFFReadoutSpec, RidgeParam
from juniper_recurrence_model.units import VariableStepLMUMemory, lmu_matrices

# LR-85 (juniper-ml notes/JUNIPER_2026-12-24_JUNIPER-ECOSYSTEM_LOGGING-REQUIREMENTS.md): a library configures no handler
# and writes no file. The NullHandler on the package's top-level logger keeps a host that configures no logging from
# getting this package's WARNING and ERROR records on stderr through logging's last-resort handler. A host that does
# configure logging gets every record, at the level it sets.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "__version__",
    "LMURegressor",
    "LMUSerializer",
    "Readout",
    "ReadoutSpec",
    "LinearReadout",
    "LinearReadoutSpec",
    "RFFReadout",
    "RFFReadoutSpec",
    "MLPReadout",
    "MLPReadoutSpec",
    "RidgeParam",
    "SequenceData",
    "load_sequence_npz",
    "sequence_data_from_arrays",
    "VariableStepLMUMemory",
    "lmu_matrices",
]
