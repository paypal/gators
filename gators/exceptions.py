# SPDX-License-Identifier: Apache-2.0
class NotFittedError(ValueError, AttributeError):
    """Raised when transform() is called before fit()."""


class SchemaError(ValueError):
    """Raised when the frame passed to transform() does not match the fitted schema."""


class SerializationError(ValueError):
    """Raised when a transformer cannot be written to, or read from, a JSON file."""


class DataQualityError(ValueError):
    """Raised by ``DataQualityCheck(on_fail="raise")`` when a frame fails its checks."""


class DataQualityWarning(UserWarning):
    """Issued by ``DataQualityCheck(on_fail="warn")`` when a frame fails its checks."""
