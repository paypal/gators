# Contributing to Gators

Thank you for your interest in contributing to Gators! We welcome contributions from the community.

## Table of Contents

- [Getting Started](#getting-started)
- [Development Environment Setup](#development-environment-setup)
- [Code Style Guidelines](#code-style-guidelines)
- [Running Tests](#running-tests)
- [Submitting Changes](#submitting-changes)
- [Reporting Issues](#reporting-issues)

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/gators.git
   cd gators
   ```
3. **Add upstream remote**:
   ```bash
   git remote add upstream https://github.com/paypal/gators.git
   ```

## Development Environment Setup

### Prerequisites

- Python 3.10 or higher (Python 3.14 recommended)
- pip and virtualenv

### Installation

1. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install the package in editable mode with dev dependencies**:
   ```bash
   pip install -e ".[dev]"
   ```

3. **Verify the installation**:
   ```bash
   python -c "import gators; print(gators.__version__)"
   ```

## Code Style Guidelines

We follow strict code quality standards to maintain consistency across the codebase.

### Tools We Use

- **Ruff** - Linting, import sorting and formatting (line length: 100)
- **mypy** - Type checking

CI runs `ruff check` and `mypy` on every pull request, and both must pass.

### Before Committing

Install the tools once (they are not part of the `dev` extra):

```bash
pip install ruff mypy pre-commit
```

Then run all code quality checks:

```bash
# Format code (add --check to only report)
ruff format gators/

# Lint code and check import order (add --fix to auto-fix)
ruff check gators/

# Type check
mypy gators/
```

### Pre-commit Hooks

A `.pre-commit-config.yaml` is provided to run Ruff (lint and format) and mypy on every commit:

```bash
pre-commit install
```

### Code Style Rules

- **Line length**: Maximum 100 characters
- **Import order**: Standard library → Third-party → Local (handled by Ruff)
- **Type hints**: Annotate public parameters and method signatures (checked by mypy)
- **Docstrings**: Use NumPy-style docstrings for public APIs; their examples run as tests
- **Naming conventions**:
  - Classes: `PascalCase`
  - Functions/methods: `snake_case`
  - Constants: `UPPER_SNAKE_CASE`

### Example Code

Transformers inherit from `_BaseTransformer`. Public parameters are typed Pydantic fields, and
anything learned in `fit` is a `PrivateAttr`:

```python
import polars as pl
from pydantic import PrivateAttr

from gators.transformer._base_transformer import ColumnSelection, _BaseTransformer


class MeanCenterer(_BaseTransformer):
    """Subtract the training mean from numeric columns.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        Columns to center. If None, all numeric columns are used.

    Examples
    --------
    >>> import polars as pl
    >>> X = pl.DataFrame({"A": [1.0, 2.0, 3.0]})
    >>> MeanCenterer(subset=["A"]).fit_transform(X)["A"].to_list()
    [-1.0, 0.0, 1.0]
    """

    subset: ColumnSelection | None = None
    _means: dict[str, float] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "MeanCenterer":
        """Compute the column means in a single pass."""
        # The base class resolves `subset` into `_subset`; it stays None when `subset` is None.
        if not self._subset:
            self._subset = [col for col, dtype in X.schema.items() if dtype.is_numeric()]
        self._means = X.select(pl.col(self._subset).mean()).row(0, named=True)
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Subtract the means in one `with_columns` call."""
        return X.with_columns([pl.col(col) - mean for col, mean in self._means.items()])
```

## Running Tests

### Quick Test Run

Run all tests:

```bash
pytest gators/
```

### With Coverage

```bash
pytest gators/ --cov=gators --cov-report=term-missing --cov-report=html
```

View HTML coverage report:
```bash
open htmlcov/index.html  # On macOS
# or
xdg-open htmlcov/index.html  # On Linux
```

### Test Specific Modules

```bash
# Test a specific module
pytest gators/encoders/

# Test a specific file
pytest gators/encoders/tests/test_onehot_encoder.py

# Test a specific test function
pytest gators/encoders/tests/test_onehot_encoder.py::test_transform_defaults
```


### Writing Tests

- Place tests in `tests/` subdirectory within each module
- Name test files: `test_*.py`
- Name test functions: `test_*`
- Use pytest fixtures for common setup
- Aim for high coverage (>85%)
- Test edge cases and error conditions

Example test structure:

```python
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.encoders import OneHotEncoder


@pytest.fixture
def sample_X():
    return pl.DataFrame({
        "category": ["A", "B", "A", "C"],
        "value": [1, 2, 3, 4]
    })


def test_basic_encoding(sample_X):
    encoder = OneHotEncoder()
    result = encoder.fit_transform(sample_X)
    
    assert "category__A" in result.columns
    assert "category__B" in result.columns
    assert result.height == 4
```

## Submitting Changes

### Branch Naming

- `feature/description` - New features
- `fix/description` - Bug fixes
- `docs/description` - Documentation changes
- `refactor/description` - Code refactoring

### Commit Messages

Follow conventional commits format:

```
type(scope): brief description

Longer explanation if needed.

Fixes #123
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

Example:
```
feat(encoders): add target encoder with smoothing

Implements target encoding with optional smoothing parameter
to handle low-frequency categories.

Fixes #45
```

### Pull Request Process

1. **Create a branch** from `master`:
   ```bash
   git checkout -b feature/my-feature
   ```

2. **Make your changes** and commit:
   ```bash
   git add .
   git commit -m "feat: add new feature"
   ```

3. **Keep your branch updated**:
   ```bash
   git fetch upstream
   git rebase upstream/master
   ```

4. **Run tests and checks**:
   ```bash
   pytest gators/
   ruff format gators/
   ruff check gators/
   mypy gators/
   ```

5. **Push to your fork**:
   ```bash
   git push origin feature/my-feature
   ```

6. **Open a Pull Request** on GitHub with:
   - Clear title and description
   - Link to related issues
   - Screenshots/examples if applicable
   - Test results

### PR Review Process

- All PRs require at least one approval
- CI checks must pass
- Code coverage should not decrease
- Address review comments promptly
- Squash commits before merging (if requested)

## Reporting Issues

### Bug Reports

Include:
- Gators version: `python -c "import gators; print(gators.__version__)"`
- Python version: `python --version`
- Operating system
- Minimal reproducible example
- Expected vs actual behavior
- Error messages and stack traces

### Feature Requests

Include:
- Clear use case description
- Proposed API/interface
- Example usage
- Why existing features don't solve the problem

### Questions

For questions about usage:
- Check existing documentation and examples
- Search closed issues
- Open a discussion (not an issue) on GitHub

## Code of Conduct

Be respectful, inclusive, and constructive in all interactions. We're building this together!

## License

By contributing to Gators, you agree that your contributions will be licensed under the Apache License 2.0.

## Questions?

Feel free to reach out by opening a discussion on GitHub or contacting the maintainers.

Thank you for contributing to Gators! 🐊
