# SPDX-License-Identifier: Apache-2.0
"""Tests for _BaseTransformer class."""

import pickle
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal
from pydantic import PrivateAttr, ValidationError
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import NotFittedError as SklearnNotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.utils.validation import check_is_fitted

from gators.data_cleaning import DropColumns, DropConstantColumns, SelectColumns
from gators.exceptions import NotFittedError, SchemaError
from gators.feature_generation import IsNull, PolynomialFeatures
from gators.imputers import NumericImputer
from gators.pipeline import Pipeline
from gators.scalers import RobustScaler, StandardScaler
from gators.scalers.box_cox import BoxCox
from gators.transformer._base_transformer import ColumnSelection, _BaseTransformer


# Create a concrete test class since _BaseTransformer is meant to be subclassed
class ConcreteTransformer(_BaseTransformer):
    """Concrete implementation for testing."""

    param1: str = "default"
    param2: int = 42


class TestBaseTransformerInitialization:
    """Test initialization behavior of _BaseTransformer."""

    def test_init_with_keyword_arguments(self):
        """Test that initialization works with keyword arguments."""
        transformer = ConcreteTransformer(param1="test", param2=100)
        assert transformer.param1 == "test"
        assert transformer.param2 == 100

    def test_init_with_defaults(self):
        """Test that initialization works with default values."""
        transformer = ConcreteTransformer()
        assert transformer.param1 == "default"
        assert transformer.param2 == 42

    def test_init_with_partial_kwargs(self):
        """Test initialization with some keyword arguments."""
        transformer = ConcreteTransformer(param1="custom")
        assert transformer.param1 == "custom"
        assert transformer.param2 == 42

    def test_init_with_positional_arguments_raises_error(self):
        """Test that positional arguments raise a clear TypeError."""
        with pytest.raises(TypeError) as exc_info:
            ConcreteTransformer("value1", 123)

        error_msg = str(exc_info.value)
        assert "does not accept positional arguments" in error_msg
        assert "Use keyword arguments instead" in error_msg
        assert "ConcreteTransformer" in error_msg
        assert "Correct" in error_msg
        assert "Wrong" in error_msg

    def test_init_with_single_positional_argument_raises_error(self):
        """Test that even a single positional argument raises TypeError."""
        with pytest.raises(TypeError) as exc_info:
            ConcreteTransformer("value1")

        assert "does not accept positional arguments" in str(exc_info.value)

    def test_init_with_mixed_args_raises_error(self):
        """Test that mixing positional and keyword arguments raises TypeError."""
        with pytest.raises(TypeError) as exc_info:
            ConcreteTransformer("value1", param2=100)

        assert "does not accept positional arguments" in str(exc_info.value)


class TestBaseTransformerValidation:
    """Test Pydantic validation behavior."""

    def test_extra_fields_forbidden(self):
        """Test that extra fields are forbidden due to model_config."""
        with pytest.raises(ValidationError) as exc_info:
            ConcreteTransformer(param1="test", unknown_param="value")

        error = exc_info.value
        assert "unknown_param" in str(error)

    def test_type_validation(self):
        """Test that Pydantic validates types."""
        with pytest.raises(ValidationError) as exc_info:
            ConcreteTransformer(param2="not_an_int")

        error = exc_info.value
        assert "param2" in str(error)


class TestBaseTransformerInheritance:
    """Test inheritance from sklearn base classes."""

    def test_inherits_from_base_estimator(self):
        """Test that _BaseTransformer inherits from BaseEstimator."""
        transformer = ConcreteTransformer()
        assert isinstance(transformer, BaseEstimator)

    def test_inherits_from_transformer_mixin(self):
        """Test that _BaseTransformer inherits from TransformerMixin."""
        transformer = ConcreteTransformer()
        assert isinstance(transformer, TransformerMixin)

    def test_has_get_params_method(self):
        """Test that transformer has get_params method from BaseEstimator."""
        transformer = ConcreteTransformer(param1="test", param2=999)
        # Note: sklearn's get_params introspection doesn't work with our custom __init__
        # but the method exists
        assert hasattr(transformer, "get_params")
        assert callable(transformer.get_params)

    def test_has_set_params_method(self):
        """Test that transformer has set_params method from BaseEstimator."""
        transformer = ConcreteTransformer()
        # Note: sklearn's set_params introspection doesn't work with our custom __init__
        # but the method exists
        assert hasattr(transformer, "set_params")
        assert callable(transformer.set_params)

    def test_attribute_access(self):
        """Test that parameters can be accessed and modified directly."""
        transformer = ConcreteTransformer(param1="test", param2=999)

        # Can read attributes
        assert transformer.param1 == "test"
        assert transformer.param2 == 999

        # Can modify attributes directly
        transformer.param1 = "updated"
        transformer.param2 = 777

        assert transformer.param1 == "updated"
        assert transformer.param2 == 777

    def test_get_params_returns_correct_values(self):
        """Test that get_params returns all model fields."""
        transformer = ConcreteTransformer(param1="custom", param2=123)
        params = transformer.get_params()

        assert "param1" in params
        assert "param2" in params
        assert params["param1"] == "custom"
        assert params["param2"] == 123

    def test_set_params_with_valid_parameters(self):
        """Test that set_params correctly updates parameters."""
        transformer = ConcreteTransformer(param1="initial", param2=100)

        result = transformer.set_params(param1="updated", param2=200)

        # Should return self
        assert result is transformer

        # Parameters should be updated
        assert transformer.param1 == "updated"
        assert transformer.param2 == 200

    def test_set_params_with_invalid_parameter(self):
        """Test that set_params raises ValueError for invalid parameters."""
        transformer = ConcreteTransformer()

        with pytest.raises(ValueError) as exc_info:
            transformer.set_params(invalid_param="value")

        error_msg = str(exc_info.value)
        assert "Invalid parameter invalid_param" in error_msg
        assert "ConcreteTransformer" in error_msg
        assert "Valid parameters are:" in error_msg


class TestBaseTransformerModelConfig:
    """Test model_config settings."""

    def test_model_config_extra_forbid(self):
        """Test that model_config forbids extra fields."""
        # This is tested indirectly through the ValidationError test
        # but we can also check the config directly
        config = _BaseTransformer.model_config
        assert config.get("extra") == "forbid"


class TestConcreteDerivedTransformer:
    """Test a more complex derived transformer."""

    def test_multiple_inheritance_levels(self):
        """Test that derived classes work correctly."""

        class DerivedTransformer(ConcreteTransformer):
            param3: float = 3.14

        transformer = DerivedTransformer(param1="derived", param2=50, param3=2.71)

        assert transformer.param1 == "derived"
        assert transformer.param2 == 50
        assert transformer.param3 == 2.71
        assert isinstance(transformer, _BaseTransformer)
        assert isinstance(transformer, BaseEstimator)
        assert isinstance(transformer, TransformerMixin)

    def test_derived_class_positional_args_error(self):
        """Test that derived classes also reject positional arguments."""

        class DerivedTransformer(ConcreteTransformer):
            param3: float = 3.14

        with pytest.raises(TypeError) as exc_info:
            DerivedTransformer("value1", 123, 4.56)

        error_msg = str(exc_info.value)
        assert "does not accept positional arguments" in error_msg
        assert "DerivedTransformer" in error_msg


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ──────────────────────────────────────────────────────────────────────────────
# Concrete transformer with fit/transform for fit_transform tests
# ──────────────────────────────────────────────────────────────────────────────


class DoubleTransformer(_BaseTransformer):
    """Multiplies every column by 2 – used purely for fit_transform tests."""

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "DoubleTransformer":
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        return X.with_columns([pl.col(c) * 2 for c in X.columns])


class TestBaseTransformerFitTransform:
    """Tests for the explicit fit_transform method on _BaseTransformer."""

    def test_fit_transform_returns_dataframe(self):
        X = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
        result = DoubleTransformer().fit_transform(X)
        assert isinstance(result, pl.DataFrame)

    def test_fit_transform_equivalent_to_fit_then_transform(self):
        X = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        t = DoubleTransformer()
        result_ft = t.fit_transform(X)
        result_seq = t.fit(X).transform(X)
        assert_frame_equal(result_ft, result_seq)

    def test_fit_transform_returns_self_is_fitted(self):
        X = pl.DataFrame({"a": [1.0, 2.0]})
        t = DoubleTransformer()
        t.fit_transform(X)
        # Subsequent transform must work (transformer was fitted)
        result = t.transform(X)
        assert_frame_equal(result, pl.DataFrame({"a": [2.0, 4.0]}))

    def test_fit_transform_passes_y(self):
        """y must be forwarded to fit() without error."""
        X = pl.DataFrame({"a": [1.0, 2.0]})
        y = pl.Series("target", [0, 1])
        result = DoubleTransformer().fit_transform(X, y=y)
        assert isinstance(result, pl.DataFrame)

    def test_fit_transform_values_correct(self):
        X = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
        result = DoubleTransformer().fit_transform(X)
        assert_frame_equal(result, pl.DataFrame({"a": [2.0, 4.0, 6.0]}))


# ──────────────────────────────────────────────────────────────────────────────
# Helpers for serialization / feature-names / inverse-transform / LazyFrame tests
# ──────────────────────────────────────────────────────────────────────────────


class ScalerLike(_BaseTransformer):
    """Transformer that uses _column_mapping and drop_columns."""

    drop_columns: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "ScalerLike":
        self._column_mapping = {c: [f"{c}__scaled"] for c in X.columns}
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        X = X.with_columns([
            (pl.col(c) * 2).alias(new)
            for c, names in self._column_mapping.items()
            for new in names
        ])
        if self.drop_columns:
            return X.drop(list(self._column_mapping))
        return X


class InplaceTransformer(_BaseTransformer):
    """Transformer that operates inplace (no column renaming)."""

    inplace: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "InplaceTransformer":
        self._column_mapping = {c: [c] for c in X.columns}
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        return X.with_columns([pl.col(c) * 2 for c in self._column_mapping])


class NoMappingTransformer(_BaseTransformer):
    """Transformer with no column mapping (e.g. row-level op)."""

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "NoMappingTransformer":
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        return X


class InvTransformer(_BaseTransformer):
    """Transformer with a real inverse_transform for wrapping tests."""

    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    drop_columns: bool = True

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "InvTransformer":
        self._column_mapping = {c: [f"{c}__doubled"] for c in X.columns}
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        X = X.with_columns([
            (pl.col(c) * 2).alias(new)
            for c, names in self._column_mapping.items()
            for new in names
        ])
        if self.drop_columns:
            return X.drop(list(self._column_mapping))
        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        reverse = {v: k for k, values in self._column_mapping.items() for v in values}
        exprs = [(pl.col(new) / 2).alias(orig) for new, orig in reverse.items() if new in X.columns]
        X = X.with_columns(exprs)
        if self.drop_columns:
            return X.drop([c for c in reverse if c in X.columns])
        return X


# ──────────────────────────────────────────────────────────────────────────────
# Serialization (save / load)
# ──────────────────────────────────────────────────────────────────────────────


class TestSerialization:
    def test_pickle_round_trip_preserves_fitted_state(self):
        X = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
        t = ScalerLike()
        t.fit(X)
        restored = pickle.loads(pickle.dumps(t))  # noqa: S301
        assert restored._is_fitted
        assert_frame_equal(restored.transform(X), t.transform(X))

    def test_save_load_round_trip(self):
        X = pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        t = ScalerLike()
        t.fit(X)
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = Path(f.name)
        try:
            t.save(path)
            loaded = _BaseTransformer.load(path)
            assert loaded._is_fitted
            assert_frame_equal(loaded.transform(X), t.transform(X))
        finally:
            path.unlink(missing_ok=True)

    def test_unfitted_transformer_pickle_round_trip(self):
        t = ScalerLike()
        restored = pickle.loads(pickle.dumps(t))  # noqa: S301
        assert not restored._is_fitted


# ──────────────────────────────────────────────────────────────────────────────
# get_feature_names_out
# ──────────────────────────────────────────────────────────────────────────────


class TestGetFeatureNamesOut:
    def test_raises_not_fitted_error(self):
        t = ScalerLike()
        with pytest.raises(NotFittedError):
            t.get_feature_names_out()

    def test_no_column_mapping_returns_input_columns(self):
        X = pl.DataFrame({"x": [1], "y": [2]})
        t = NoMappingTransformer()
        t.fit(X)
        assert t.get_feature_names_out() == ["x", "y"]

    def test_drop_columns_true(self):
        X = pl.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]})
        t = ScalerLike(drop_columns=True)
        t.fit(X)
        assert t.get_feature_names_out() == ["a__scaled", "b__scaled", "c__scaled"]

    def test_drop_columns_false(self):
        X = pl.DataFrame({"a": [1.0], "b": [2.0]})
        t = ScalerLike(drop_columns=False)
        t.fit(X)
        assert t.get_feature_names_out() == ["a", "b", "a__scaled", "b__scaled"]

    def test_inplace_returns_input_columns(self):
        X = pl.DataFrame({"a": [1.0], "b": [2.0]})
        t = InplaceTransformer()
        t.fit(X)
        assert t.get_feature_names_out() == ["a", "b"]

    def test_selector_returns_selected_features(self):
        from gators.feature_selection import CorrelationSelector

        X = pl.DataFrame(
            {
                "a": [1.0, 2.0, 3.0, 4.0, 5.0],
                "b": [1.1, 2.1, 3.1, 4.1, 5.1],
                "c": [5.0, 3.0, 1.0, 4.0, 2.0],
            }
        )
        sel = CorrelationSelector(importance={"a": 0.9, "b": 0.4, "c": 0.7})
        sel.fit(X)
        names = sel.get_feature_names_out()
        assert "b" not in names
        assert "a" in names
        assert "c" in names

    def test_with_numeric_imputer_inplace(self):
        from gators.imputers import NumericImputer

        X = pl.DataFrame({"a": [1.0, None], "b": [None, 2.0], "c": ["x", "y"]})
        t = NumericImputer(strategy="mean", inplace=True)
        t.fit(X)
        assert t.get_feature_names_out() == ["a", "b", "c"]

    def test_with_standard_scaler_drop_columns_true(self):
        from gators.scalers import StandardScaler

        X = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        t = StandardScaler(inplace=False, drop_columns=True)
        t.fit(X)
        assert t.get_feature_names_out() == ["a__standard_scale", "b__standard_scale"]

    @pytest.mark.parametrize(
        "make",
        [
            lambda: SelectColumns(subset=["b"]),
            lambda: DropColumns(subset=["a"]),
            lambda: DropConstantColumns(),
            lambda: PolynomialFeatures(subset=["a", "b"], degree=2),
            lambda: IsNull(),
            lambda: Pipeline(
                steps=[
                    ("imp", NumericImputer(strategy="mean")),
                    ("sel", SelectColumns(subset=["a", "b"])),
                ]
            ),
        ],
    )
    def test_matches_transform_output(self, make):
        X = pl.DataFrame({"a": [1.0, None, 3.0], "b": [4.0, 5.0, 6.0], "k": [1, 1, 1]})
        t = make().fit(X)
        assert t.get_feature_names_out() == t.transform(X).columns

    def test_falls_back_to_mapping_when_transform_fails(self):
        class Failing(ScalerLike):
            def transform(self, X):
                raise RuntimeError("needs rows")

        t = Failing(drop_columns=True).fit(pl.DataFrame({"a": [1.0]}))
        assert t.get_feature_names_out() == ["a__scaled"]

    def test_input_features_checked(self):
        X = pl.DataFrame({"a": [1.0], "b": [2.0]})
        t = SelectColumns(subset=["a"]).fit(X)
        assert t.get_feature_names_out(["a", "b"]) == ["a"]
        with pytest.raises(ValueError, match="input_features"):
            t.get_feature_names_out(["b"])

    def test_sklearn_pipeline_feature_names(self):
        X = pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        sk = SkPipeline(
            [("sel", SelectColumns(subset=["b"])), ("scale", StandardScaler(inplace=False))]
        ).fit(X)
        assert list(sk.get_feature_names_out()) == sk.transform(X).columns


# ──────────────────────────────────────────────────────────────────────────────
# Default inverse_transform raises NotImplementedError
# ──────────────────────────────────────────────────────────────────────────────


class TestDefaultInverseTransform:
    def test_raises_not_implemented_for_unfeatured_transformer(self):
        X = pl.DataFrame({"a": [1.0]})
        t = NoMappingTransformer()
        t.fit(X)
        with pytest.raises(NotImplementedError, match="does not support inverse_transform"):
            t.inverse_transform(X)

    def test_unfitted_scaler_inverse_raises_not_fitted(self):
        from gators.scalers import StandardScaler

        X = pl.DataFrame({"a": [1.0]})
        t = StandardScaler()
        with pytest.raises(NotFittedError):
            t.inverse_transform(X)

    def test_wrapped_inverse_checks_fitted(self):
        t = InvTransformer()
        X = pl.DataFrame({"a": [2.0, 4.0]})
        with pytest.raises(NotFittedError):
            t.inverse_transform(X)

    def test_wrapped_inverse_works_when_fitted(self):
        X = pl.DataFrame({"a": [1.0, 2.0]})
        t = InvTransformer()
        t.fit(X)
        X_t = t.transform(X)
        restored = t.inverse_transform(X_t)
        assert_frame_equal(restored, X.cast(pl.Float64))


# ──────────────────────────────────────────────────────────────────────────────
# LazyFrame support
# ──────────────────────────────────────────────────────────────────────────────


class TestLazyFrameSupport:
    def test_fit_with_lazy_frame(self):
        X = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        t = ScalerLike()
        t.fit(X.lazy())
        assert t._is_fitted
        assert t._input_columns == ["a", "b"]

    def test_transform_with_lazy_frame(self):
        """transform keeps a LazyFrame lazy and gives the eager result on collect."""
        X = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
        t = ScalerLike()
        t.fit(X)
        result = t.transform(X.lazy())
        assert isinstance(result, pl.LazyFrame)
        assert_frame_equal(result.collect(), t.transform(X))

    def test_fit_transform_with_lazy_frame(self):
        """fit_transform collects to fit, then returns its result as a LazyFrame."""
        X = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
        t = ScalerLike()
        result = t.fit_transform(X.lazy())
        assert isinstance(result, pl.LazyFrame)
        assert t._is_fitted
        assert_frame_equal(result.collect(), ScalerLike().fit_transform(X))

    def test_lazy_frame_collects_once_per_step(self):
        """fit_transform collects the LazyFrame exactly once before fit+transform."""
        X = pl.DataFrame({"a": [1.0, 2.0]})
        t = ScalerLike()
        calls = []
        original_collect = pl.LazyFrame.collect

        def counting_collect(self, *args, **kwargs):
            calls.append(1)
            return original_collect(self, *args, **kwargs)

        pl.LazyFrame.collect = counting_collect
        try:
            t.fit_transform(X.lazy())
        finally:
            pl.LazyFrame.collect = original_collect
        assert len(calls) == 1

    def test_fit_with_lazy_frame_as_keyword_argument(self):
        """LazyFrame passed as X=... keyword arg is collected in wrapped_fit."""
        X = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
        t = ScalerLike()
        t.fit(X=X.lazy())
        assert t._is_fitted
        assert t._input_columns == ["a"]

    def test_transform_with_lazy_frame_as_keyword_argument(self):
        """LazyFrame passed as X=... keyword arg is collected in wrapped_transform."""
        X = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
        t = ScalerLike()
        t.fit(X)
        result = t.transform(X=X.lazy())
        assert isinstance(result, pl.LazyFrame)
        assert_frame_equal(result.collect(), t.transform(X))


# ──────────────────────────────────────────────────────────────────────────────
# _input_columns tracked automatically
# ──────────────────────────────────────────────────────────────────────────────


class TestInputColumnsTracking:
    def test_input_columns_set_after_fit(self):
        X = pl.DataFrame({"x": [1], "y": [2], "z": [3]})
        t = NoMappingTransformer()
        t.fit(X)
        assert t._input_columns == ["x", "y", "z"]

    def test_input_columns_set_with_lazy_frame(self):
        X = pl.DataFrame({"a": [1], "b": [2]})
        t = NoMappingTransformer()
        t.fit(X.lazy())
        assert t._input_columns == ["a", "b"]

    def test_input_columns_not_set_when_x_is_none(self):
        t = NoMappingTransformer()
        t.fit(X=None)
        assert t._input_columns == []


# ──────────────────────────────────────────────────────────────────────────────
# _is_fitted flag and check_is_fitted guard
# ──────────────────────────────────────────────────────────────────────────────


class TestIsFittedFlag:
    def test_is_false_before_fit(self):
        assert not NoMappingTransformer()._is_fitted

    def test_is_true_after_fit(self):
        X = pl.DataFrame({"a": [1.0]})
        t = NoMappingTransformer()
        t.fit(X)
        assert t._is_fitted

    def test_check_is_fitted_raises_before_fit(self):
        t = NoMappingTransformer()
        with pytest.raises(NotFittedError, match="not fitted"):
            t.check_is_fitted()

    def test_check_is_fitted_passes_after_fit(self):
        X = pl.DataFrame({"a": [1.0]})
        t = NoMappingTransformer()
        t.fit(X)
        t.check_is_fitted()  # must not raise

    def test_transform_raises_before_fit(self):
        X = pl.DataFrame({"a": [1.0]})
        with pytest.raises(NotFittedError):
            NoMappingTransformer().transform(X)

    def test_error_message_contains_class_name(self):
        t = DoubleTransformer()
        with pytest.raises(NotFittedError, match="DoubleTransformer"):
            t.check_is_fitted()

    def test_is_true_after_fit_transform(self):
        X = pl.DataFrame({"a": [1.0]})
        t = DoubleTransformer()
        t.fit_transform(X)
        assert t._is_fitted

    def test_not_reset_between_refits(self):
        X1 = pl.DataFrame({"a": [1.0]})
        X2 = pl.DataFrame({"b": [2.0]})
        t = NoMappingTransformer()
        t.fit(X1)
        assert t._is_fitted
        t.fit(X2)
        assert t._is_fitted


class SubsetTransformer(_BaseTransformer):
    """Auto-detects numeric columns when ``subset`` is None, as most transformers do."""

    subset: ColumnSelection | None = None
    factor: float = 2.0

    def fit(self, X, y=None):
        if not self._subset:
            self._subset = [c for c, dt in X.schema.items() if dt.is_numeric()]
        return self

    def transform(self, X):
        return X.with_columns([pl.col(c) * self.factor for c in self._subset])


class TestSubsetContract:
    """``fit`` resolves ``subset`` into ``subset_`` and leaves the parameter unchanged."""

    @pytest.fixture
    def X(self):
        return pl.DataFrame(
            {"id": [1, 2], "amt_a": [1.0, 2.0], "amt_b": [3.0, 4.0], "s": ["x", "y"]}
        )

    def test_fit_keeps_subset_none(self, X):
        t = SubsetTransformer().fit(X)
        assert t.subset is None
        assert t.subset_ == ["id", "amt_a", "amt_b"]

    def test_fit_does_not_alias_user_list(self, X):
        cols = ["amt_a"]
        t = SubsetTransformer(subset=cols).fit(X)
        t._subset.append("amt_b")
        assert t.subset == ["amt_a"]
        assert cols == ["amt_a"]

    def test_subset_before_fit_raises(self):
        with pytest.raises(NotFittedError):
            SubsetTransformer().subset_

    def test_refit_on_other_columns(self, X):
        t = SubsetTransformer().fit(X)
        t.fit(X.select("amt_b", "s"))
        assert t.subset_ == ["amt_b"]

    def test_selector_by_dtype_and_name(self, X):
        t = SubsetTransformer(subset=cs.numeric() - cs.by_name("id"))
        result = t.fit_transform(X)
        assert t.subset_ == ["amt_a", "amt_b"]
        assert result["id"].to_list() == [1, 2]
        assert result["amt_a"].to_list() == [2.0, 4.0]

    def test_selector_by_pattern(self, X):
        t = SubsetTransformer(subset=cs.matches("^amt_")).fit(X)
        assert t.subset_ == ["amt_a", "amt_b"]

    def test_selector_matching_nothing_raises(self, X):
        with pytest.raises(ValueError, match="matched no columns"):
            SubsetTransformer(subset=cs.temporal()).fit(X)

    def test_invalid_subset_type_raises(self):
        with pytest.raises(ValidationError):
            SubsetTransformer(subset="amt_a")

    def test_selector_survives_pickle(self, X):
        t = SubsetTransformer(subset=cs.starts_with("amt_")).fit(X)
        loaded = pickle.loads(pickle.dumps(t))
        assert_frame_equal(loaded.transform(X), t.transform(X))

    def test_nested_fit_keeps_subset_set_by_subclass(self, X):
        class Child(SubsetTransformer):
            def fit(self, X, y=None):
                self._subset = ["amt_b"]
                return super().fit(X, y)

        assert Child().fit(X).subset_ == ["amt_b"]


class TestSklearnMetaEstimators:
    """``clone``, ``check_is_fitted``, ``cross_val_score`` and ``GridSearchCV`` (A5)."""

    @pytest.fixture
    def Xy(self):
        rng = np.random.default_rng(0)
        X = pl.DataFrame(
            {
                "id": np.arange(40),
                "a": rng.normal(size=40),
                "b": rng.normal(size=40),
                "s": ["x"] * 40,
            }
        ).with_columns(
            pl.when(pl.col("id") % 5 == 0).then(None).otherwise(pl.col("a")).alias("a")
        )
        y = np.tile([0, 1], 20)
        return X, y

    @pytest.mark.parametrize(
        "transformer",
        [
            NumericImputer(strategy="mean", subset=["a"]),
            RobustScaler(),
            BoxCox(lambdas={"a": 0.5}),
            StandardScaler(subset=cs.numeric() - cs.by_name("id")),
        ],
        ids=["list", "tuple", "dict", "selector"],
    )
    def test_clone_unfitted(self, transformer):
        cloned = clone(transformer)
        assert type(cloned) is type(transformer)
        assert cloned is not transformer
        assert repr(cloned.get_params()) == repr(transformer.get_params())

    def test_clone_fitted_is_unfitted_with_original_params(self, Xy):
        X, _ = Xy
        imputer = NumericImputer(strategy="mean").fit(X)
        cloned = clone(imputer)
        assert cloned.subset is None
        assert not cloned._is_fitted
        assert cloned.fit(X.select("b")).subset_ == ["b"]

    def test_clone_pipeline_clones_steps(self):
        pipe = Pipeline(
            steps=[("imp", NumericImputer(strategy="mean", subset=["a"])), ("rs", RobustScaler())]
        )
        cloned = clone(pipe)
        assert cloned.named_steps["imp"] is not pipe.named_steps["imp"]
        assert cloned.named_steps["imp"].subset == ["a"]

    def test_check_is_fitted(self, Xy):
        X, _ = Xy
        imputer = NumericImputer(strategy="mean")
        with pytest.raises(SklearnNotFittedError):
            check_is_fitted(imputer)
        check_is_fitted(imputer.fit(X))

    def test_cross_val_score_and_grid_search(self, Xy):
        X, y = Xy
        prep = Pipeline(
            steps=[
                ("imp", NumericImputer(strategy="mean")),
                ("sel", SelectColumns(subset=cs.numeric())),
            ]
        )
        model = SkPipeline([("prep", prep), ("lr", LogisticRegression())])
        assert len(cross_val_score(model, X, y, cv=2)) == 2
        search = GridSearchCV(model, {"prep__imp__strategy": ["mean", "median"]}, cv=2)
        search.fit(X, y)
        assert search.best_params_["prep__imp__strategy"] in {"mean", "median"}


class TestSchemaValidation:
    """``transform`` checks the columns it reads against the schema seen by ``fit``."""

    @pytest.fixture
    def X(self):
        return pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "s": ["x", "y"]})

    def test_missing_column_named(self, X):
        t = SubsetTransformer().fit(X)
        with pytest.raises(SchemaError, match=r"missing.*\['b'\]"):
            t.transform(X.drop("b"))

    def test_changed_dtype_named(self, X):
        t = SubsetTransformer().fit(X)
        with pytest.raises(SchemaError, match=r"'a' \(fit: Float64, transform: Int64\)"):
            t.transform(X.with_columns(pl.col("a").cast(pl.Int64)))

    def test_extra_and_reordered_columns_pass(self, X):
        t = SubsetTransformer().fit(X)
        out = t.transform(X.select("s", "b", "a").with_columns(z=pl.lit(1)))
        assert out.columns == ["s", "b", "a", "z"]
        assert out["a"].to_list() == [2.0, 4.0]

    def test_unread_column_may_be_missing(self, X):
        t = SubsetTransformer(subset=["a"]).fit(X)
        assert t.transform(X.select("a"))["a"].to_list() == [2.0, 4.0]

    def test_null_dtype_matches_any(self):
        X = pl.DataFrame({"a": [1.0, 2.0], "n": [None, None]})
        t = SubsetTransformer(subset=["a", "n"]).fit(X)
        t.transform(X.with_columns(pl.col("n").cast(pl.Float64)))

    def test_no_source_columns_requires_all_fitted_columns(self, X):
        t = ConcreteTransformer()
        t._is_fitted = True
        t._input_columns = list(X.columns)
        t._input_dtypes = dict(X.schema)
        with pytest.raises(SchemaError, match=r"\['s'\]"):
            t._validate_schema(X.drop("s"))

    def test_transform_inside_refit_not_validated(self, X):
        class FitCallsTransform(SubsetTransformer):
            def fit(self, X, y=None):
                super().fit(X)
                self.transform(X)
                return self

        t = FitCallsTransform().fit(X)
        t.fit(X.rename({"a": "c"}))
        assert t.subset_ == ["c", "b"]

    def test_pipeline_steps_validate(self, X):
        pipe = Pipeline(steps=[("t", SubsetTransformer())]).fit(X)
        with pytest.raises(SchemaError, match="SubsetTransformer"):
            pipe.transform(X.drop("a"))

    def test_align_schema(self, X):
        t = SubsetTransformer().fit(X)
        X_new = pl.DataFrame({"b": [5, 6], "z": [0, 0], "a": [1.0, 2.0], "s": ["p", "q"]})
        aligned = t.align_schema(X_new)
        assert aligned.schema == X.schema
        assert t.transform(aligned)["b"].to_list() == [10.0, 12.0]

    def test_align_schema_lazy_and_fill_missing(self, X):
        t = SubsetTransformer().fit(X)
        aligned = t.align_schema(X.drop("b").lazy(), fill_missing=True)
        assert isinstance(aligned, pl.LazyFrame)
        assert aligned.collect_schema() == X.schema
        assert aligned.collect()["b"].null_count() == 2

    def test_align_schema_missing_raises(self, X):
        t = SubsetTransformer().fit(X)
        with pytest.raises(SchemaError, match=r"\['b'\]"):
            t.align_schema(X.drop("b"))

    def test_align_schema_bad_cast_raises(self, X):
        t = SubsetTransformer().fit(X)
        with pytest.raises(SchemaError, match="could not cast"):
            t.align_schema(X.with_columns(a=pl.lit("not a number")))

    def test_align_schema_requires_fit(self, X):
        with pytest.raises(NotFittedError):
            SubsetTransformer().align_schema(X)


# ---------------------------------------------------------------------------
# Fallbacks of get_feature_names_out when transform fails on an empty frame
# ---------------------------------------------------------------------------


class _FailsOnEmpty:
    """Mixin whose transform raises on an empty frame, so the schema probe fails."""

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        if X.height == 0:
            raise RuntimeError("needs rows")
        return X


class EmptyFailingNoMapping(_FailsOnEmpty, _BaseTransformer):
    def fit(self, X, y=None):
        return self

    transform = _FailsOnEmpty.transform


class EmptyFailingSelector(_FailsOnEmpty, _BaseTransformer):
    _selected_features: list[str] = PrivateAttr(default_factory=list)

    def fit(self, X, y=None):
        self._selected_features = [X.columns[0]]
        return self

    transform = _FailsOnEmpty.transform


class EmptyFailingMapped(_FailsOnEmpty, _BaseTransformer):
    inplace: bool = False
    drop_columns: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X, y=None):
        self._column_mapping = {X.columns[0]: [f"{X.columns[0]}__new"]}
        return self

    transform = _FailsOnEmpty.transform


class TestFeatureNamesOutFallback:
    X = pl.DataFrame({"a": [1.0], "b": [2.0]})

    def test_no_mapping(self):
        assert EmptyFailingNoMapping().fit(self.X).get_feature_names_out() == ["a", "b"]

    def test_selected_features(self):
        assert EmptyFailingSelector().fit(self.X).get_feature_names_out() == ["a"]

    @pytest.mark.parametrize(
        ("params", "expected"),
        [
            ({"inplace": True}, ["a", "b"]),
            ({"drop_columns": True}, ["b", "a__new"]),
            ({"drop_columns": False}, ["a", "b", "a__new"]),
        ],
    )
    def test_column_mapping(self, params, expected):
        t = EmptyFailingMapped(**params).fit(self.X)
        assert t.get_feature_names_out() == expected

    def test_no_recorded_schema_skips_probe(self):
        t = ScalerLike().fit(self.X)
        t._input_dtypes = {}
        assert t._probe_feature_names_out() is None
        assert t.get_feature_names_out() == ["a__scaled", "b__scaled"]


class TestLazyKeywordArguments:
    def test_eager_only_transform_collects_lazy_keyword_frame(self):
        from gators.imputers import KNNImputer

        X = pl.DataFrame({"a": [1.0, None, 3.0], "b": [1.0, 2.0, 3.0]})
        imp = KNNImputer(n_neighbors=1).fit(X)
        out = imp.transform(X=X.lazy())
        assert_frame_equal(out.collect() if isinstance(out, pl.LazyFrame) else out, imp.transform(X))

    def test_fit_transform_lazy_keyword_frame(self):
        from gators.encoders import TargetEncoder

        X = pl.DataFrame({"A": ["a", "b", "a", "b"]})
        y = pl.Series([1.0, 0.0, 1.0, 0.0])
        out = TargetEncoder(cv=2, shuffle=False).fit_transform(X=X.lazy(), y=y)
        assert isinstance(out, pl.LazyFrame)

    def test_selector_subset_needs_a_dataframe(self):
        with pytest.raises(TypeError, match="selector subset needs a polars DataFrame"):
            StandardScaler(subset=cs.numeric()).fit(np.array([[1.0]]))


def test_like_and_filter_target_helpers():
    from gators.transformer._base_transformer import _filter_target, _like

    other = pl.DataFrame({"a": [1]})
    assert isinstance(_like(pl.LazyFrame(), other), pl.LazyFrame)
    assert _like(pl.DataFrame(), other) is other
    y = pl.DataFrame({"y": [1, 2]})
    assert_frame_equal(_filter_target(y, pl.Series([True, False])), pl.DataFrame({"y": [1]}))


_SUPERVISED = [
    ("gators.encoders", "TargetEncoder"),
    ("gators.encoders", "CatBoostEncoder"),
    ("gators.encoders", "LeaveOneOutEncoder"),
    ("gators.encoders", "WOEEncoder"),
    ("gators.feature_selection", "InformationValueSelector"),
    ("gators.feature_selection", "MutualInformationSelector"),
]


@pytest.mark.parametrize("module, name", _SUPERVISED)
@pytest.mark.parametrize("to_target", [
    lambda y: y.to_numpy(), lambda y: y.to_list(), lambda y: tuple(y), lambda y: y.to_pandas(),
], ids=["numpy", "list", "tuple", "pandas"])
def test_array_like_y_matches_series_y(module, name, to_target):
    """fit and fit_transform accept the array-like y that sklearn tools pass."""
    import importlib

    cls = getattr(importlib.import_module(module), name)
    rng = np.random.default_rng(0)
    X = pl.DataFrame({
        "a": rng.normal(size=60), "b": rng.normal(size=60), "c": rng.choice(["x", "y", "z"], 60),
    })
    y = (X["a"] > 0).cast(pl.Int64)
    expected = cls().fit(X, y).transform(X)
    assert_frame_equal(cls().fit(X, to_target(y)).transform(X), expected)
    assert_frame_equal(cls().fit(X, y=to_target(y)).transform(X), expected)
    assert_frame_equal(cls().fit_transform(X, to_target(y)), cls().fit_transform(X, y))


def test_grid_search_with_numpy_y_and_target_encoder():
    from gators.encoders import TargetEncoder

    rng = np.random.default_rng(0)
    X = pl.DataFrame({"a": rng.normal(size=90), "c": rng.choice(["x", "y", "z"], 90)})
    y = (X["a"] > 0).cast(pl.Int8).to_numpy()
    pipe = SkPipeline([
        ("prep", Pipeline(steps=[("enc", TargetEncoder(subset=["c"], cv=3))])),
        ("model", LogisticRegression()),
    ])
    search = GridSearchCV(pipe, {"model__C": [0.1, 1.0]}, cv=3).fit(X, y)
    assert search.best_params_["model__C"] in (0.1, 1.0)


class TestPerFitCaches:
    """Schema-check and feature-name caches stay correct across refits and edits."""

    X = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})

    def test_schema_drift_after_cached_pass_still_raises(self):
        scaler = StandardScaler().fit(self.X)
        scaler.transform(self.X)  # caches this schema as valid
        with pytest.raises(SchemaError, match="different dtype"):
            scaler.transform(self.X.with_columns(pl.col("a").cast(pl.Int64)))
        with pytest.raises(SchemaError, match="missing"):
            scaler.transform(self.X.drop("a"))
        scaler.transform(self.X)

    def test_lazy_schema_drift_after_cached_pass_still_raises(self):
        scaler = StandardScaler().fit(self.X)
        scaler.transform(self.X.lazy())
        with pytest.raises(SchemaError):
            scaler.transform(self.X.lazy().with_columns(pl.col("a").cast(pl.Int64)))

    def test_refit_on_other_schema_resets_schema_cache(self):
        scaler = StandardScaler().fit(self.X)
        scaler.transform(self.X)
        X_int = self.X.cast(pl.Int64)
        scaler.fit(X_int)
        scaler.transform(X_int)
        with pytest.raises(SchemaError):
            scaler.transform(self.X)

    def test_feature_names_follow_refit_and_set_params(self):
        poly = PolynomialFeatures(subset=["a", "b"], degree=2).fit(self.X)
        names = poly.get_feature_names_out()
        assert poly.get_feature_names_out() == names
        poly.set_params(degree=3).fit(self.X)
        assert poly.get_feature_names_out() == poly.transform(self.X).columns
        assert len(poly.get_feature_names_out()) > len(names)
        drop = DropColumns(subset=["a"]).fit(self.X)
        assert drop.get_feature_names_out() == ["b"]
        drop.fit(self.X.with_columns(c=pl.lit(1.0)))
        assert drop.get_feature_names_out() == ["b", "c"]

    def test_feature_names_cache_returns_a_copy(self):
        drop = DropColumns(subset=["a"]).fit(self.X)
        drop.get_feature_names_out().append("oops")
        assert drop.get_feature_names_out() == ["b"]

    def test_private_attribute_write_invalidates_cache(self):
        scaler = StandardScaler().fit(self.X)
        scaler.get_feature_names_out()
        scaler.transform(self.X)
        scaler._input_dtypes = {"a": pl.Int64, "b": pl.Float64}
        with pytest.raises(SchemaError):
            scaler.transform(self.X)

    def test_pipeline_feature_names_follow_step_changes(self):
        pipe = Pipeline(steps=[("drop", DropColumns(subset=["a"]))]).fit(self.X)
        assert pipe.get_feature_names_out() == ["b"]
        pipe.steps[0][1].fit(self.X.with_columns(c=pl.lit(1.0)))
        pipe.steps[0][1]._subset = ["b"]
        assert pipe.get_feature_names_out() == ["a"]

    def test_unpickle_without_cache_attributes(self):
        scaler = StandardScaler().fit(self.X)
        state = scaler.__getstate__()
        for name in ("_schema_cache", "_feature_names_cache"):
            state["__pydantic_private__"].pop(name)
        restored = StandardScaler.__new__(StandardScaler)
        restored.__setstate__(state)
        assert_frame_equal(restored.transform(self.X), scaler.transform(self.X))
        assert restored.get_feature_names_out() == ["a", "b"]

    def test_set_output_pandas_does_not_recurse(self):
        pd = pytest.importorskip("pandas")
        scaler = StandardScaler().fit(self.X).set_output(transform="pandas")
        out = scaler.transform(self.X)
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == ["a", "b"]
        assert scaler._sklearn_output_config == {"transform": "pandas"}
