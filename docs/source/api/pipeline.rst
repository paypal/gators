Pipeline
========

* :class:`~gators.pipeline.pipeline.Pipeline` - Chain multiple transformers, and an optional final model
* :class:`~gators.pipeline.data_quality.DataQualityCheck` - Compare a frame with the training data: nulls, ranges and categories
* :class:`~gators.pipeline.model_handoff.ModelHandoff` - Convert the frame to the input of a model, in the fitted column order
* :class:`~gators.pipeline.target_transform.TransformedTargetRegressor` - Fit a regressor on a transformed target and map its predictions back

.. toctree::
   :hidden:

   ../gators.pipeline
