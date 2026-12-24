ONNX Export
===========

Export a fitted ``Pipeline`` (or single transformer) to ONNX and run inference with ONNX Runtime.

Every converter follows the same tensor naming convention: inputs are named ``{col}__in``
and outputs use the resulting Gators column name. Dtypes are derived from each transformer's
``_input_dtypes``/``_output_dtypes`` (Polars ``String`` -> ONNX ``STRING``, ``Boolean`` -> ``BOOL``,
integer/temporal dtypes -> ``INT64``, floats -> ``FLOAT``/``DOUBLE`` per ``float_datatype``).

``CharacterStatistics``, ``ExtractSubstring``, ``Length``, ``NGram``, ``Occurrences``,
``PatternDetector``, ``RegexExtractFeatures``, ``StringSimilarity`` and ``WordStatistics`` export to
graphs that use the custom ops of ``onnxruntime-extensions``. Install it with
``pip install "gators[onnx-extensions]"`` to run them (Python 3.13 or older as of version 0.15.2);
exporting does not need it. These graphs read a null string as ``""``.

A final model is not exported: export ``pipeline[:-1]`` and join the model's own ONNX export with
``pipeline_to_scoring_onnx``.

Graph Export
------------

.. autofunction:: gators.onnx_converters.to_onnx_graph

.. autofunction:: gators.onnx_converters.pipeline_to_onnx

.. autofunction:: gators.onnx_converters.pipeline_to_scoring_onnx

Compatibility Check
--------------------

.. autofunction:: gators.onnx_converters.check_pipeline_onnx_compatibility

Inference
---------

.. autofunction:: gators.onnx_converters.create_session

.. autofunction:: gators.onnx_converters.run_session

Exceptions
----------

.. autoclass:: gators.onnx_converters.OnnxNotSupportedError
   :show-inheritance:
