# SPDX-License-Identifier: Apache-2.0
"""Linear dimensionality-reduction transformers."""

from gators.decomposition.pca import PCA
from gators.decomposition.truncated_svd import TruncatedSVD

__all__ = ["PCA", "TruncatedSVD"]
