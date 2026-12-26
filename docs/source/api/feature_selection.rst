Feature Selection
=================

* :func:`~gators.feature_selection.compute_iv` - Compute Information Value (IV) for features
* :func:`~gators.feature_selection.feature_stability_index` - Measure feature importance stability
* :class:`~gators.feature_selection.CorrelationSelector` - Select features by correlation threshold
* :class:`~gators.feature_selection.FeatureStabilitySelector` - Select features by stability score
* :class:`~gators.feature_selection.InformationValueSelector` - Select features by information value
* :class:`~gators.feature_selection.MutualInformationSelector` - Select features by mutual information
* :class:`~gators.feature_selection.PermutationImportanceSelector` - Select features by permutation importance
* :class:`~gators.feature_selection.PSIFilter` - Filter features by population stability index
* :class:`~gators.feature_selection.RFE` - Recursive feature elimination to a fixed number of features
* :class:`~gators.feature_selection.RFECV` - Recursive feature elimination with the count chosen by cross-validation
* :class:`~gators.feature_selection.SelectFromModel` - Select features by a fitted model's importances or coefficients
* :class:`~gators.feature_selection.SelectKBest` - Keep the k features with the best univariate score
* :class:`~gators.feature_selection.SelectPercentile` - Keep the top percentile of features by univariate score
* :func:`~gators.feature_selection.select_k_best_stable_features` - Select the top stable features

.. toctree::
   :hidden:

   ../gators.feature_selection
