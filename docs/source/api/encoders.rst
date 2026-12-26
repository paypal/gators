Encoders
========

Categorical Encoding
--------------------

* :class:`~gators.encoders.contrast_encoders.BackwardDifferenceEncoder` - Backward difference contrast coding
* :class:`~gators.encoders.base_n_encoder.BaseNEncoder` - Base-N digit encoding (binary is base 2)
* :class:`~gators.encoders.binary_encoder.BinaryEncoder` - Binary encoding for categorical features
* :class:`~gators.encoders.catboost_encoder.CatBoostEncoder` - CatBoost-style encoding
* :class:`~gators.encoders.count_encoder.CountEncoder` - Frequency-based encoding
* :class:`~gators.encoders.hash_encoder.HashEncoder` - Hashing trick encoding
* :class:`~gators.encoders.contrast_encoders.HelmertEncoder` - Helmert contrast coding
* :class:`~gators.encoders.label_encoder.LabelEncoder` - Integer encoding of the target labels ``y``
* :class:`~gators.encoders.leave_one_out_encoder.LeaveOneOutEncoder` - Leave-one-out encoding
* :class:`~gators.encoders.multi_hot_encoder.MultiHotEncoder` - Multi-hot encoding of list columns
* :class:`~gators.encoders.onehot_encoder.OneHotEncoder` - One-hot encoding
* :class:`~gators.encoders.ordinal_encoder.OrdinalEncoder` - Ordinal encoding for ordered categories
* :class:`~gators.encoders.contrast_encoders.PolynomialEncoder` - Orthogonal polynomial contrast coding
* :class:`~gators.encoders.rare_category_encoder.RareCategoryEncoder` - Handle rare categories
* :class:`~gators.encoders.contrast_encoders.SumEncoder` - Sum (deviation) contrast coding
* :class:`~gators.encoders.target_encoder.TargetEncoder` - Target encoding with smoothing, cross-fitting and multiclass targets
* :class:`~gators.encoders.woe_encoder.WOEEncoder` - Weight of Evidence encoding

.. toctree::
   :hidden:

   ../gators.encoders
