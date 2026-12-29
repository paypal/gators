Decomposition
=============

Linear Dimensionality Reduction
-------------------------------

* :class:`~gators.decomposition.pca.PCA` - Principal component analysis (centred SVD), with optional whitening and variance-ratio component selection
* :class:`~gators.decomposition.truncated_svd.TruncatedSVD` - Truncated SVD without centring (latent semantic analysis on TF-IDF or count features)

Both are fitted with an exact NumPy SVD, append ``{prefix}__{i}`` component columns, drop the
decomposed columns by default (``drop_columns=True``), and export to ONNX as a single ``MatMul``.

.. toctree::
   :hidden:

   ../gators.decomposition
