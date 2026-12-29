# SPDX-License-Identifier: Apache-2.0
"""JSON persistence of fitted transformers.

A file holds the public parameters and the fitted private attributes of a transformer, with a
format version. Reading one builds only Polars, NumPy and standard-library values, and
transformers derived from ``_BaseTransformer``: no code stored in the file is run.

JSON has no notation for most fitted values, so a value it cannot hold is written as an object
with a single ``$``-prefixed key, such as ``{"$float": "nan"}`` or ``{"$tuple": [1, 2]}``.
"""

import base64
import importlib
import io
import json
import math
import re
import warnings
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import polars.selectors as cs

from ..exceptions import SerializationError

FORMAT = "gators-json"
FORMAT_VERSION = 1

# Keys of the serialised form of a Polars expression that carry a pickled Python function or
# the path of a compiled plugin. Loading either one can run arbitrary code.
_UNSAFE_EXPR_KEY = re.compile(r"anonymous|callback|plugin|python|udf|object", re.IGNORECASE)

_SIMPLE_DTYPES: dict[str, Any] = {
    d.__name__: d
    for d in (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Int128, pl.UInt8, pl.UInt16, pl.UInt32,
        pl.UInt64, pl.Float32, pl.Float64, pl.Boolean, pl.String, pl.Binary, pl.Date, pl.Time,
        pl.Null, pl.Categorical, pl.Enum, pl.Datetime, pl.Duration, pl.Decimal, pl.List,
        pl.Array, pl.Struct,
    )
}  # fmt: skip


# ── dtypes ───────────────────────────────────────────────────────────────────


def _encode_dtype(dtype: Any) -> Any:
    """Encode a Polars dtype as its name, or as a list ``[name, *arguments]``."""
    name = dtype.__name__ if isinstance(dtype, type) else type(dtype).__name__
    if name not in _SIMPLE_DTYPES:
        raise SerializationError(f"The dtype {dtype!r} has no JSON form.")
    if isinstance(dtype, type):
        return name
    if isinstance(dtype, pl.Enum):
        return [name, dtype.categories.to_list()]
    if isinstance(dtype, pl.Datetime):
        return [name, dtype.time_unit, dtype.time_zone]
    if isinstance(dtype, pl.Duration):
        return [name, dtype.time_unit]
    if isinstance(dtype, pl.Decimal):
        return [name, dtype.precision, dtype.scale]
    if isinstance(dtype, pl.List):
        return [name, _encode_dtype(dtype.inner)]
    if isinstance(dtype, pl.Array):
        # ``inner`` of a multi-dimensional array is itself an array.
        return [name, _encode_dtype(dtype.inner), dtype.size]
    if isinstance(dtype, pl.Struct):
        return [name, [[f.name, _encode_dtype(f.dtype)] for f in dtype.fields]]
    return [name]


def _decode_dtype(spec: Any) -> Any:
    if isinstance(spec, str):
        return _SIMPLE_DTYPES[spec]
    name, *args = spec
    dtype = _SIMPLE_DTYPES[name]
    if name == "List":
        return dtype(_decode_dtype(args[0]))
    if name == "Array":
        return dtype(_decode_dtype(args[0]), args[1])
    if name == "Struct":
        return dtype({field: _decode_dtype(inner) for field, inner in args[0]})
    return dtype(*args)


# ── expressions and frames ───────────────────────────────────────────────────


def _check_expr(tree: Any) -> None:
    """Refuse an expression that carries a Python function or a compiled plugin."""
    if isinstance(tree, dict):
        for key, value in tree.items():
            if _UNSAFE_EXPR_KEY.search(key):
                raise SerializationError(
                    "An expression that wraps a Python function or a plugin has no safe JSON "
                    "form. Use native Polars expressions, or save with format='pickle'."
                )
            _check_expr(value)
    elif isinstance(tree, list):
        for value in tree:
            _check_expr(value)


def _encode_expr(expr: pl.Expr) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = json.loads(expr.meta.serialize(format="json"))
    _check_expr(tree)
    return tree


def _decode_expr(tree: Any) -> pl.Expr:
    _check_expr(tree)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pl.Expr.deserialize(io.StringIO(json.dumps(tree)), format="json")
    except Exception as exc:
        raise SerializationError(
            "A stored Polars expression cannot be read by the installed Polars "
            f"({pl.__version__}): {exc}"
        ) from exc


def _encode_frame(frame: pl.DataFrame) -> str:
    buffer = io.BytesIO()
    frame.write_ipc(buffer)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_frame(text: str) -> pl.DataFrame:
    return pl.read_ipc(io.BytesIO(base64.b64decode(text)), use_pyarrow=False)


# ── values ───────────────────────────────────────────────────────────────────


def _encode_datetime(value: datetime) -> Any:
    zone = value.tzinfo
    if zone is None:
        return value.isoformat()
    key = getattr(zone, "key", None)
    if key is None:
        return value.isoformat()
    return [value.replace(tzinfo=None).isoformat(), key, value.fold]


def _decode_datetime(spec: Any) -> datetime:
    if isinstance(spec, str):
        return datetime.fromisoformat(spec)
    text, key, fold = spec
    return datetime.fromisoformat(text).replace(tzinfo=ZoneInfo(key), fold=fold)


def _encode(value: Any, where: str) -> Any:
    """Return the JSON form of ``value``; ``where`` names it in an error message."""
    from ._base_transformer import _BaseTransformer

    if isinstance(value, Enum):
        raise SerializationError(_no_json_form(value, where))
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.generic):
        return {"$numpy": [value.dtype.str, _encode(value.item(), where)]}
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"$float": repr(value)}
    if isinstance(value, _BaseTransformer):
        return {"$transformer": _encode_transformer(value, where)}
    if isinstance(value, dict):
        if all(isinstance(k, str) and not k.startswith("$") for k in value):
            return {k: _encode(v, f"{where}[{k!r}]") for k, v in value.items()}
        return {
            "$dict": [[_encode(k, where), _encode(v, f"{where}[{k!r}]")] for k, v in value.items()]
        }
    if isinstance(value, list):
        return [_encode(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if type(value) is tuple:
        return {"$tuple": [_encode(v, f"{where}[{i}]") for i, v in enumerate(value)]}
    if isinstance(value, (set, frozenset)):
        tag = "$set" if isinstance(value, set) else "$frozenset"
        return {tag: [_encode(v, where) for v in sorted(value, key=repr)]}
    if isinstance(value, np.ndarray):
        flat = [_encode(v, where) for v in value.ravel().tolist()]
        return {"$ndarray": [value.dtype.str, list(value.shape), flat]}
    if isinstance(value, pl.DataFrame):
        return {"$dataframe": _encode_frame(value)}
    if isinstance(value, pl.Series):
        return {"$series": [value.name, _encode_frame(value.alias("s").to_frame())]}
    if isinstance(value, pl.Expr):
        tag = "$selector" if cs.is_selector(value) else "$expr"
        return {tag: _encode_expr(value)}
    if isinstance(value, pl.DataType) or (
        isinstance(value, type) and issubclass(value, pl.DataType)
    ):
        return {"$dtype": _encode_dtype(value)}
    if isinstance(value, datetime):
        return {"$datetime": _encode_datetime(value)}
    if isinstance(value, date):
        return {"$date": value.isoformat()}
    if isinstance(value, time):
        return {"$time": value.isoformat()}
    if isinstance(value, timedelta):
        return {"$timedelta": [value.days, value.seconds, value.microseconds]}
    if isinstance(value, Decimal):
        return {"$decimal": str(value)}
    if isinstance(value, bytes):
        return {"$bytes": base64.b64encode(value).decode("ascii")}
    raise SerializationError(_no_json_form(value, where))


def _no_json_form(value: Any, where: str) -> str:
    message = (
        f"{where} is a {type(value).__module__}.{type(value).__name__}, which has no JSON form. "
        "Use format='pickle' to save it."
    )
    if hasattr(value, "predict"):
        message += (
            " For a pipeline that ends in a model, another option is to save the model in its own "
            "format and the steps before it with `pipe[:-1].save('features.json')`."
        )
    return message


_DECODERS: dict[str, Any] = {
    "$float": float,
    "$tuple": lambda v: tuple(_decode(x) for x in v),
    "$set": lambda v: {_decode(x) for x in v},
    "$frozenset": lambda v: frozenset(_decode(x) for x in v),
    "$dict": lambda v: {_decode(k): _decode(x) for k, x in v},
    "$numpy": lambda v: np.dtype(v[0]).type(_decode(v[1])),
    "$ndarray": lambda v: np.array([_decode(x) for x in v[2]], dtype=v[0]).reshape(v[1]),
    "$dataframe": _decode_frame,
    "$series": lambda v: _decode_frame(v[1]).to_series().alias(v[0]),
    "$expr": _decode_expr,
    # Polars reads a selector back as a plain expression.
    "$selector": lambda tree: _decode_expr(tree).meta.as_selector(),
    "$dtype": _decode_dtype,
    "$datetime": _decode_datetime,
    "$date": date.fromisoformat,
    "$time": time.fromisoformat,
    "$timedelta": lambda v: timedelta(*v),
    "$decimal": Decimal,
    "$bytes": base64.b64decode,
    "$transformer": lambda v: _decode_transformer(v),
}


def _decode(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, dict):
        if len(value) == 1:
            ((tag, content),) = value.items()
            if tag.startswith("$"):
                if tag not in _DECODERS:
                    raise SerializationError(f"Unknown value type {tag!r} in the file.")
                return _DECODERS[tag](content)
        return {k: _decode(v) for k, v in value.items()}
    return value


# ── transformers ─────────────────────────────────────────────────────────────


def _encode_transformer(transformer: Any, where: str = "") -> dict[str, Any]:
    from ._base_transformer import _CACHE_ATTRS

    cls = type(transformer)
    prefix = f"{where}." if where else f"{cls.__name__}."
    skip = {*_CACHE_ATTRS, "_in_fit"}
    private = transformer.__pydantic_private__ or {}
    return {
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "params": {
            name: _encode(getattr(transformer, name), prefix + name) for name in cls.model_fields
        },
        "state": {
            name: _encode(value, prefix + name)
            for name, value in private.items()
            if name not in skip
        },
    }


def _find_class(path: str) -> type:
    """Return the transformer class called ``path``, importing only modules of gators.

    A class defined elsewhere is found when its module is already imported.
    """
    from ._base_transformer import _BaseTransformer

    module, _, name = path.rpartition(".")
    if module.startswith("gators."):
        try:
            importlib.import_module(module)
        except ImportError:
            # The module moved in another release: its package still exports the class.
            package = ".".join(module.split(".")[:2])
            try:
                found = getattr(importlib.import_module(package), name, None)
            except ImportError:
                found = None
            if isinstance(found, type) and issubclass(found, _BaseTransformer):
                return found
    pending: list[type] = [_BaseTransformer]
    while pending:
        cls = pending.pop()
        if f"{cls.__module__}.{cls.__qualname__}" == path:
            return cls
        pending += cls.__subclasses__()
    raise SerializationError(
        f"The file needs the transformer class {path!r}, which gators does not define. "
        "If it is your own class, import its module before loading."
    )


def _decode_transformer(content: dict[str, Any]) -> Any:
    cls: Any = _find_class(content["class"])
    state = {name: _decode(value) for name, value in content["state"].items()}
    params: dict[str, Any] = {}
    for name, value in content["params"].items():
        try:
            params[name] = _decode(value)
        except SerializationError:
            # A selector written by another Polars version: the columns it matched are known.
            if name != "subset" or not isinstance(state.get("_subset"), list):
                raise
            params[name] = state["_subset"]
    unknown = sorted(set(params) - set(cls.model_fields))
    if unknown:
        raise SerializationError(
            f"{cls.__name__} has no parameter {unknown} in this version of gators."
        )
    # Public attributes such as ``mapping_`` hold fitted values, not constructor arguments.
    fitted = {name: params.pop(name) for name in list(params) if name.endswith("_")}
    transformer = cls(**params)
    for name, value in fitted.items():
        setattr(transformer, name, value)
    known = cls.__private_attributes__
    for name, value in state.items():
        if name in known:
            setattr(transformer, name, value)
    return transformer


def write_json(transformer: Any, path: str | Path) -> None:
    """Write ``transformer`` to ``path`` in the JSON format."""
    from .. import __version__

    document = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "gators_version": __version__,
        "polars_version": pl.__version__,
        "transformer": _encode_transformer(transformer),
    }
    # Encoded in full before the file is opened, so a failure leaves an existing file intact.
    text = json.dumps(document, allow_nan=False, ensure_ascii=False)
    Path(path).write_text(text, encoding="utf-8")


def read_json(path: str | Path) -> Any:
    """Read a transformer written by :func:`write_json`."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SerializationError(
            f"{str(path)!r} is not a gators JSON file. If it is a pickle file that you trust, "
            "load it with format='pickle'."
        ) from exc
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise SerializationError(f"{str(path)!r} is not a gators JSON file.")
    version = document.get("format_version")
    if not isinstance(version, int) or version > FORMAT_VERSION:
        raise SerializationError(
            f"{str(path)!r} uses format version {version}, written by gators "
            f"{document.get('gators_version')}. This version reads up to {FORMAT_VERSION}: "
            "upgrade gators to load it."
        )
    return _decode_transformer(document["transformer"])
