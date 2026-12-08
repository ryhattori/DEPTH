"""DEPTH (Damage-robust Estimation of Placement in Three-dimensional Histology): brain sections placed in the
3-D mouse atlas (Allen CCFv3), on CPU."""
from .models import MODEL_VERSION, DownloadCancelled, download_model, download_size, model_installed, models_dir
from .device import cuda_available
from .place import place_folder, place_images, place_readings, read_image

__version__ = "1.0.0"
__all__ = ["MODEL_VERSION", "DownloadCancelled", "cuda_available", "download_model", "download_size", "model_installed", "models_dir",
           "place_folder", "place_images", "place_readings",
           "read_image", "__version__"]
