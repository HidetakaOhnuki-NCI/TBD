"""Manual retina annotation and shared-GMM IB4 mask generation."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ib4mask")
except PackageNotFoundError:
    __version__ = "0.3.0.dev0"
