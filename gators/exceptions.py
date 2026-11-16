# SPDX-License-Identifier: Apache-2.0
class NotFittedError(ValueError, AttributeError):
    """Raised when transform() is called before fit()."""


class SchemaError(ValueError):
    """Raised when the frame passed to transform() does not match the fitted schema."""
