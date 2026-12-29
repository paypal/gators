Feature Generation - Numeric
=============================

Mathematical Operations
-----------------------

* :class:`~gators.feature_generation.asymmetry_index_features.AsymmetryIndexFeatures` - Generate asymmetry index features
* :class:`~gators.feature_generation.comparison_features.ComparisonFeatures` - Compare columns
* :class:`~gators.feature_generation.concentration_index_features.ConcentrationIndexFeatures` - Generate concentration index features
* :class:`~gators.feature_generation.distance_features.DistanceFeatures` - Calculate distance between columns
* :class:`~gators.feature_generation.entropy_features.EntropyFeatures` - Generate Shannon entropy features
* :class:`~gators.feature_generation.fourier_features.FourierFeatures` - Generate Fourier basis features
* :class:`~gators.feature_generation.function_transformer.FunctionTransformer` - Apply a named function, a callable or Polars expressions
* :class:`~gators.feature_generation.generalized_ratio_features.GeneralizedRatioFeatures` - Generate generalized ratio features
* :class:`~gators.feature_generation.hhi_features.HHIFeatures` - Generate Herfindahl-Hirschman index features
* :class:`~gators.feature_generation.math_features.MathFeatures` - Mathematical operations between columns
* :class:`~gators.feature_generation.ratio_features.RatioFeatures` - Calculate ratio between columns
* :class:`~gators.feature_generation.plan_rotation_features.PlanRotationFeatures` - Rotate features in space
* :class:`~gators.feature_generation.polynomial_features.PolynomialFeatures` - Generate polynomial features
* :class:`~gators.feature_generation.scalar_math_features.ScalarMathFeatures` - Scalar mathematical operations
* :class:`~gators.feature_generation.spline_features.SplineFeatures` - Generate B-spline basis features
* :class:`~gators.feature_generation.weighted_sum_features.WeightedSumFeatures` - Generate weighted sum features

Conditions and Rules
--------------------

* :class:`~gators.feature_generation.condition_features.ConditionFeatures` - Condition-based features
* :class:`~gators.feature_generation.is_null.IsNull` - Generate null indicator features
* :class:`~gators.feature_generation.rule_features.RuleFeatures` - Apply business rules

Group Features
--------------

* :class:`~gators.feature_generation.expanding_window_features.ExpandingWindowFeatures` - Generate expanding (cumulative) window statistics
* :class:`~gators.feature_generation.ewm_features.EWMFeatures` - Generate exponentially weighted moving statistics
* :class:`~gators.feature_generation.group_statistics_features.GroupStatisticsFeatures` - Generate group-based statistics
* :class:`~gators.feature_generation.group_lag_features.GroupLagFeatures` - Generate group-based lag features
* :class:`~gators.feature_generation.rolling_statistics_features.RollingStatisticsFeatures` - Generate rolling window statistics features
* :class:`~gators.feature_generation.row_statistics_features.RowStatisticsFeatures` - Generate row-based statistics features

List Columns
------------

* :class:`~gators.feature_generation.list_features.ListFeatures` - Aggregate list columns (length, sum, mean, contains, ...)

.. toctree::
   :hidden:

   ../gators.feature_generation
