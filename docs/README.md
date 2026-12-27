# Gators Documentation

This directory contains the Sphinx documentation for the gators package, published at
https://paypal.github.io/gators/.

## Structure

```
docs/
├── Makefile, make.bat
├── source/
│   ├── conf.py              # Sphinx configuration
│   ├── index.rst            # Main page
│   ├── installation.rst     # Installation guide
│   ├── quickstart.rst       # Quick start guide
│   ├── upgrading.rst        # Upgrade notes between versions
│   ├── examples.rst         # Index of the example notebooks
│   ├── examples/            # Example notebooks
│   ├── benchmarking.rst     # Benchmark results
│   ├── about.rst            # About the project
│   ├── api_reference.rst    # API reference, by category
│   ├── api/                 # Transformer lists, one page per category
│   ├── gators.*.rst         # Class documentation, one page per subpackage
│   ├── _static/             # Static files
│   └── _templates/          # Template overrides
└── build/                   # Generated documentation (git-ignored)
```

## Building the Documentation

Install the dependencies from the repository root. The `onnx` and `notebook` extras are needed for
the ONNX API page and the highlighting of the example notebooks:

```bash
pip install -e ".[dev,notebook,onnx]"
```

The example notebooks also need [pandoc](https://pandoc.org/installing.html), which is not a
Python package.

Then build the HTML pages:

```bash
cd docs
make html
```

Open `docs/build/html/index.html` in your browser to view them. To start fresh, run `make clean`
first.

The build should finish without warnings. Please fix any that your change introduces.

## Updating the Documentation

- **Docstrings** are picked up at the next build.
- **New transformers** need an entry in `source/api/<category>.rst`; the `gators.*.rst` pages pick
  up whatever the subpackage exports. Update the transformer counts too, in the main `README.md`,
  `CLAUDE.md`, `conf.py`, `index.rst`, `about.rst` and `api_reference.rst`.
- **Benchmark tables** in `benchmarking.rst` are copied from the results in `benchmarks/`.

The `gators.*.rst` pages are written by hand. Don't regenerate them with `sphinx-apidoc --force`,
which would overwrite them.
