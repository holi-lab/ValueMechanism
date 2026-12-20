"""Code for "Dual Mechanisms of Value Expression: Intrinsic vs. Prompted Values in LLMs"."""

from .constants import SCHWARTZ_VALUES, VALUE_DEFINITIONS, VALUES
from .models import get_down_proj, get_layers, load_model, load_model_config
from .neurons import identify_layer_neurons as identify_value_neurons
from .steering import add_vector, scale_neurons
from .vectors import (
    diff_in_means,
    load_vectors,
    orthogonalize,
    save_vectors,
    shared_unique_axes,
)

__version__ = "1.0.0"

__all__ = [
    "SCHWARTZ_VALUES",
    "VALUES",
    "VALUE_DEFINITIONS",
    "load_model",
    "load_model_config",
    "get_layers",
    "get_down_proj",
    "diff_in_means",
    "orthogonalize",
    "shared_unique_axes",
    "save_vectors",
    "load_vectors",
    "identify_value_neurons",
    "add_vector",
    "scale_neurons",
]
