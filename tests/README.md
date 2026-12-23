# Tests for the Telco Customer Churn project

These tests are written against the functions and API in this project ZIP.
They use small synthetic DataFrames for unit tests; they do not retrain models
on the full Telco dataset or overwrite the project's saved model/results.

## Install test dependencies

```bash
pip install pytest pandas numpy scikit-learn xgboost fastapi httpx joblib
```

## Run all tests

Run this command from the project root (the folder containing `src/`, `app/`,
`Data/`, and `tests/`):

```bash
pytest -v
```

Run one test module:

```bash
pytest -v tests/test_data_processing.py
```

## Important notes from the current project snapshot

- `test_main.py` checks that the threshold saved with the selected model is the
  threshold belonging to that model's lowest validation cost. In the supplied
  `src/main.py`, the selected model is saved with the variable `best_threshold`
  left over from the final model in the loop. The test therefore currently
  fails and identifies a real model-selection/persistence bug.
- `src/model/train.py` saves under the project-root `models/` directory, while
  `app/main.py` loads from the project-root `model/` directory. These paths need
  to be made consistent before the API can reliably serve the newly selected
  model.
- The ZIP contains a pre-existing `model/XGB.joblib` artifact that was created
  with a different pandas / scikit-learn environment than the one used to run
  this test suite. `test_api.py` mocks the artifact load at import time and
  injects a small fake model for endpoint tests. This keeps API tests isolated
  from the binary artifact and tests the request/response behavior itself.

The suite is intentionally not changing your application code. Fix the issues
above in the application, then run `pytest -v` again.
