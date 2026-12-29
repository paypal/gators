# SPDX-License-Identifier: Apache-2.0
"""Shallow boosted trees that correct the predictions of a blend."""

from collections.abc import Sequence
from typing import Any

import numpy as np

# Probabilities closer than this to 0 or 1 are clipped before their logarithm.
_EPSILON = 1e-6
_SHARED = {"max_depth": 2, "learning_rate": 0.05, "subsample": 0.8, "min_child_weight": 5}


class Stacker:
    """Boosted trees of depth 2 that start from a blend and learn what to add to it.

    The features are the predictions of the members: numbers for a regression, the probability of
    the second class for a binary task, and the log-probability of each class otherwise. The trees
    add to the blend on the scale of the numbers, the logit or the log-probabilities, so without
    any useful split the blend stays as it is.

    Parameters
    ----------
    module : module
        ``xgboost`` or ``lightgbm``.
    task : {"binary", "multiclass", "regression"}
        Learning task.
    objective : str
        Objective of the library.
    random_state : int
        Seed of the row samples.
    """

    def __init__(self, module: Any, task: str, objective: str, random_state: int) -> None:
        self.library = module.__name__
        self.task = task
        self.scale = 1.0
        suffix = "Regressor" if task == "regression" else "Classifier"
        options = {**_SHARED, "objective": objective, "random_state": random_state}
        if self.library == "xgboost":
            # The margin that this gives is 0, so that the trees only hold the correction.
            options |= {"tree_method": "hist", "base_score": 0.5 if task == "binary" else 0.0}
            self.model = getattr(module, f"XGB{suffix}")(**options)
        else:
            options |= {"subsample_freq": 1, "deterministic": True, "force_row_wise": True}
            self.model = getattr(module, f"LGBM{suffix}")(**options, verbosity=-1)

    def _features(self, predictions: Sequence[np.ndarray]) -> np.ndarray:
        if self.task == "regression":
            return np.column_stack(predictions).astype(np.float32)
        if self.task == "binary":
            return np.column_stack([p[:, 1] for p in predictions]).astype(np.float32)
        return np.log(np.clip(np.hstack(predictions), _EPSILON, 1)).astype(np.float32)

    def _margin(self, blend: np.ndarray) -> np.ndarray:
        """Return the blend on the scale to which the trees add."""
        if self.task == "regression":
            return blend.astype(float) / self.scale
        clipped = np.clip(blend.astype(float), _EPSILON, 1 - _EPSILON)
        if self.task == "binary":
            return np.log(clipped[:, 1] / (1 - clipped[:, 1]))
        return np.log(clipped)

    def fit(
        self,
        predictions: Sequence[np.ndarray],
        blend: np.ndarray,
        y: np.ndarray,
        weight: Any,
        n_rounds: int,
        n_threads: int,
    ) -> "Stacker":
        """Fit ``n_rounds`` rounds on out-of-fold predictions of the members and their blend."""
        if self.task == "regression":
            self.scale = float(np.std(y)) or 1.0
            y = y / self.scale
        margin = "base_margin" if self.library == "xgboost" else "init_score"
        self.model.set_params(n_estimators=n_rounds, n_jobs=n_threads)
        self.model.fit(
            self._features(predictions), y, sample_weight=weight, **{margin: self._margin(blend)}
        )
        return self

    def predict(
        self, predictions: Sequence[np.ndarray], blend: np.ndarray, n_rounds: int | None = None
    ) -> np.ndarray:
        """Return the corrected probabilities or numbers, with the first ``n_rounds`` rounds."""
        features = self._features(predictions)
        if self.library == "xgboost":
            rounds = None if n_rounds is None else (0, n_rounds)
            added = self.model.predict(features, output_margin=True, iteration_range=rounds)
        else:
            predict = getattr(self.model, "predict_proba", self.model.predict)
            added = predict(features, raw_score=True, num_iteration=n_rounds)
        total = self._margin(blend) + added
        if self.task == "regression":
            return total * self.scale
        if self.task == "binary":
            second = 1 / (1 + np.exp(-total))
            return np.column_stack([1 - second, second])
        odds = np.exp(total - total.max(axis=1, keepdims=True))
        return odds / odds.sum(axis=1, keepdims=True)

    def onnx_nodes(
        self, model: Any, members: Sequence[str], blend: str, output: str
    ) -> tuple[list[Any], list[Any]]:
        """Return the ONNX nodes and constants of ``predict``, from tensor names to ``output``.

        ``model`` is ``self.model`` as converted by onnxmltools.
        """
        from onnx import TensorProto, helper

        nodes: list[Any] = []
        constants: list[Any] = []

        def constant(name: str, value: float) -> str:
            constants.append(helper.make_tensor(f"stack_{name}", TensorProto.FLOAT, [], [value]))
            return f"stack_{name}"

        def add(op: str, inputs: Sequence[str], name: str, **attributes: Any) -> str:
            nodes.append(helper.make_node(op, inputs, [name], **attributes))
            return name

        low, high = constant("low", _EPSILON), constant("high", 1 - _EPSILON)
        one, scale = constant("one", 1.0), constant("scale", self.scale)
        columns = list(members)
        if self.task == "binary":
            constants.append(helper.make_tensor("stack_second", TensorProto.INT64, [1], [1]))
            columns = [
                add("Gather", [name, "stack_second"], f"stack_column_{i}", axis=1)
                for i, name in enumerate(columns)
            ]
            blend = add("Gather", [blend, "stack_second"], "stack_blend", axis=1)
        features = add("Concat", columns, "stack_joined", axis=1)
        if self.task == "multiclass":
            clipped = add("Clip", [features, low, one], "stack_joined_clipped")
            features = add("Log", [clipped], "stack_features")

        # The trees alone: the converted classifiers would turn the correction into probabilities.
        trees = next(n for n in model.graph.node if n.op_type.startswith("TreeEnsemble"))
        attributes = {
            a.name.replace("class_", "target_"): helper.get_attribute_value(a)
            for a in trees.attribute
            if a.name.startswith(("nodes_", "class_", "target_"))
        }
        n_targets = self.model.n_classes_ if self.task == "multiclass" else 1
        added = add(
            "TreeEnsembleRegressor",
            [features],
            "stack_added",
            domain="ai.onnx.ml",
            n_targets=int(n_targets),
            **attributes,
        )
        if self.task == "regression":
            add("Add", [blend, add("Mul", [added, scale], "stack_scaled")], output)
            return nodes, constants
        clipped = add("Clip", [blend, low, high], "stack_clipped")
        margin = add("Log", [clipped], "stack_log")
        if self.task == "multiclass":
            add("Softmax", [add("Add", [margin, added], "stack_total")], output, axis=1)
            return nodes, constants
        other = add("Log", [add("Sub", [one, clipped], "stack_other")], "stack_other_log")
        margin = add("Sub", [margin, other], "stack_margin")
        second = add("Sigmoid", [add("Add", [margin, added], "stack_total")], "stack_proba")
        add("Concat", [add("Sub", [one, second], "stack_first"), second], output, axis=1)
        return nodes, constants
