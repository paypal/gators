AutoML
======

* :class:`~gators.automl.auto_gbt.AutoGBT` - Preprocess, tune and train an XGBoost or LightGBM model from a raw frame
* :class:`~gators.automl.feature_planner.FeaturePlanner` - Choose the preprocessing of a tree model from the column dtypes

Good to know
------------

* **Integer codes** look like quantities. Name them:
  ``AutoGBT(planner=FeaturePlanner(roles={"store_id": "categorical"}))``.
* **Fixed parameters**: ``model_params`` takes precedence over the search, also when the two use
  different names for a parameter, such as ``eta`` and ``learning_rate``.
* **Grouped rows**: with ``fit(X, y, groups=...)`` and an integer ``cv``, all rows of a group stay in
  the same fold.
* **Dates stored as text** are recognised. Times ending in ``Z`` or in an offset such as ``+02:00`` are
  converted to UTC, so hours and weekdays are those of UTC. Add a local-time column before ``fit`` if
  local hours matter.
* **ONNX export** does not cover dates stored as text or list columns. Parse the dates, and replace the
  lists with :class:`~gators.feature_generation.ListFeatures` or
  :class:`~gators.encoders.MultiHotEncoder`, before ``fit``.

.. toctree::
   :hidden:

   ../gators.automl
