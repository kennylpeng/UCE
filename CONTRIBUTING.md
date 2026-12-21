# Contributing

On Python 3.11 or later, install UCE with benchmark and test dependencies from
the repository root:

```bash
python -m pip install -e '.[benchmarks,api,dev,visualization]'
python -m pytest
```

The analysis library also supports Python 3.10. Its tests need only
`python -m pip install -e '.[dev,visualization]'` and
`python -m pytest tests`. CI checks this separately from the benchmark/API suite;
all checks use saved or synthetic inputs and make no paid API calls.

The core library uses NumPy, SciPy, pandas, and scikit-learn. Keep model and API
imports optional so saved binary activations can be analyzed on CPU without
installing an inference stack. Model-specific dependencies are listed under
`benchmarks/requirements/`; use separate environments when versions conflict.

Add tests for changes to numerical behavior, missing-data handling, split
isolation, or cache compatibility. Tests must use synthetic inputs or mocks and
must not download models or issue paid API requests. Some adapter tests require
optional packages and skip when those packages are unavailable.

Benchmark configuration is part of a run's identity. Pin model and dataset
revisions, retain ordered input hashes, and choose a new output directory when
changing evaluation settings. Keep test annotations out of training-time
selection and interpretation. Preserve unanswered judgments as unanswered.

Do not edit the historical snapshot in `results/` to reflect a new run. Add a
separate dated snapshot with its own configuration, diagnostics, and provenance.
Report overall averages over the same datasets and distinguish hypothesis-level
significance from a statistical comparison between models.

Clear notebook outputs and execution counts before submitting a notebook. Keep
texts, caches, model weights, credentials, and machine-specific notes outside
the published source tree. Describe user-visible behavior and relevant validation
when submitting changes.
