Data Cleaning
=============

Column Operations
-----------------

* :class:`~gators.data_cleaning.cast_columns.CastColumns` - Cast columns to different data types
* :class:`~gators.data_cleaning.drop_columns.DropColumns` - Drop specified columns
* :class:`~gators.data_cleaning.rename_columns.RenameColumns` - Rename columns
* :class:`~gators.data_cleaning.select_columns.SelectColumns` - Retain only specified columns
* :class:`~gators.data_cleaning.unnest_struct.UnnestStruct` - Flatten struct columns into one column per field

Quality Filters
---------------

* :class:`~gators.data_cleaning.correlation_filter.CorrelationFilter` - Remove highly correlated features
* :class:`~gators.data_cleaning.drop_constant_columns.DropConstantColumns` - Remove constant columns
* :class:`~gators.data_cleaning.drop_duplicate_columns.DropDuplicateColumns` - Remove duplicate columns
* :class:`~gators.data_cleaning.drop_duplicate_rows.DropDuplicateRows` - Remove duplicate rows
* :class:`~gators.data_cleaning.drop_high_nan_ratio.DropHighNaNRatio` - Drop columns with high missing ratio
* :class:`~gators.data_cleaning.drop_low_cardinality.DropLowCardinality` - Drop low cardinality columns
* :class:`~gators.data_cleaning.drop_missing_rows.DropMissingRows` - Drop rows with missing values, keeping ``y`` aligned
* :class:`~gators.data_cleaning.drop_near_constant_columns.DropNearConstantColumns` - Drop near-constant columns
* :class:`~gators.data_cleaning.high_cardinality_filter.HighCardinalityFilter` - Filter high cardinality features
* :class:`~gators.data_cleaning.replace.Replace` - Replace values in columns
* :class:`~gators.data_cleaning.sentinel_to_null.SentinelToNull` - Convert sentinel values (-999, "N/A", inf, ...) to null
* :class:`~gators.data_cleaning.round_digits.RoundDigits` - Round numeric columns to a fixed number of decimal places
* :class:`~gators.data_cleaning.round_significant_digits.RoundSignificantDigits` - Round numeric columns to a fixed number of significant figures
* :class:`~gators.data_cleaning.variance_filter.VarianceFilter` - Remove low variance features

.. toctree::
   :hidden:

   ../gators.data_cleaning
