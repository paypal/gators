# SPDX-License-Identifier: Apache-2.0
"""Run the ``Examples`` block of every public docstring, so the documented output stays true."""

import doctest
import importlib
import pkgutil
import warnings

import pytest

import gators

MODULES = sorted(
    m.name
    for m in pkgutil.walk_packages(gators.__path__, "gators.")
    if ".tests" not in m.name and not m.name.endswith(".tests")
)


@pytest.mark.parametrize("module_name", MODULES)
def test_docstring_examples(module_name: str) -> None:
    module = importlib.import_module(module_name)
    tests = [
        t
        for t in doctest.DocTestFinder().find(module, module_name)
        if t.examples and t.filename == module.__file__
    ]
    if not tests:
        pytest.skip("no docstring examples")
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS)
    report: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for test in tests:
            runner.run(test, out=report.append)
    result = runner.summarize(verbose=False)
    assert result.failed == 0, "".join(report)
