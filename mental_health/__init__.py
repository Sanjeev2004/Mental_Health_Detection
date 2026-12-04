"""Three-class mental health text classification for study and demonstration.

The public functions here do not load model weights. Inference lives in
``mental_health.inference`` and imports PyTorch only when it is called.
"""

from mental_health.preprocess import clean_text

__version__ = "1.0.0"

__all__ = ["__version__", "clean_text"]
