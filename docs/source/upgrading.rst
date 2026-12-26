Upgrading to 2.0.0
==================

This page lists the changes that can affect code or models written for gators 1.4. The
`changelog <https://github.com/paypal/gators/blob/master/CHANGELOG.md>`_ has the full list, with the
new features.

.. contents::
   :local:
   :depth: 1

Breaking changes
----------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Transformer
     - 1.4
     - 2.0.0
   * - :class:`~gators.scalers.StandardScaler`
     - Divides by the sample standard deviation (``ddof=1``)
     - Divides by the population standard deviation (``ddof=0``), as scikit-learn does
   * - :class:`~gators.scalers.YeoJohnson`
     - ``inplace=False`` names its columns ``{col}__yeojonhson``
     - The columns are named ``{col}__yeojohnson``
   * - :class:`~gators.feature_generation_dt.BusinessTimeFeatures`
     - ``weekend_days`` counts from 1 (Monday) to 7 (Sunday), so the default marks Friday and Saturday
     - ``weekend_days`` counts from 0 (Monday) to 6 (Sunday), so the default marks Saturday and Sunday

What to do:

* **StandardScaler**: outputs change slightly, most on small data. Fit the scaler and any model behind it
  again.
* **YeoJohnson**: rename the columns wherever your code selects them by name.
* **BusinessTimeFeatures**: if you passed ``weekend_days``, subtract 1 from each day. If you used the
  default, train again the models that use these features.

.. code-block:: python

    # 1.4: Saturday and Sunday
    BusinessTimeFeatures(subset=['ts'], weekend_days=[6, 7])

    # 2.0.0: Saturday and Sunday, now also the default
    BusinessTimeFeatures(subset=['ts'], weekend_days=[5, 6])

Other changes in results
------------------------

* :class:`~gators.feature_generation_str.Contains` matches substrings literally. Pass ``regex=True`` for
  regular expressions, which cannot be exported to ONNX.
* :class:`~gators.feature_generation.MathFeatures` keeps the decimals of ``div`` on integer columns: 1 / 5
  gives 0.2, not 0. Dividing an integer by 0 gives infinity, or NaN for 0 / 0, instead of null. Train again
  the models that use these features.
* :class:`~gators.imputers.NumericImputer` ignores NaN when it computes the mean or median.
* :class:`~gators.imputers.KNNImputer` measures distances on the features each row has, instead of using
  complete rows only.
* :class:`~gators.discretizers.TreeBasedDiscretizer` makes at most ``num_bins`` bins, no longer needs
  LightGBM and ignores ``random_state``.
* :class:`~gators.discretizers.KMeansDiscretizer` leaves nulls and NaN out of the clustering, and may
  find different bins.
* :class:`~gators.decomposition.PCA` and :class:`~gators.decomposition.TruncatedSVD` raise a
  ``ValueError`` when they are fitted on NaN or infinite values.

ONNX models to export again
---------------------------

Exported graphs do not change when you upgrade. Export these again to get the fixes:

* scalers and numeric feature generators, including comparisons, conditions and rules, applied to integer
  columns or to columns of different number types;
* sums, row statistics, ratios, concentration measures, comparisons, conditions and rules applied to
  columns with missing values;
* clippers with only a lower or an upper bound;
* discretizers applied to integer columns with fractional bin edges;
* datetime features on ``Date``, ``Time``, ``ms`` or ``ns`` columns, or on datetimes before 1970;
* ``CombineFeatures`` with nulls;
* ``CastColumns`` from strings with nulls;
* ``NumericImputer`` on integer columns;
* ``KNNImputer``, ``Startswith`` and ``Endswith``.

``QuantileTransformer`` and discretizer graphs are also faster once exported again.
