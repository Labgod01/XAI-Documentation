# Reproducibility check (not part of the framework)

Extra material for the thesis: it shows that the framework's explanations can be
reproduced from the same settings. The framework and its evaluation do not use
anything in this folder.

- `method_adapters.py`: one `explain_fn` per XAI method, with the same settings as
  `xai_methods/run_<method>`, returning the explanation as an array (no plots, no files).
- `test_reproducibility.py`: (A) every adapter explains 3 instances 3 times and must give
  identical results; (B) the adapters' explanation of the query instance is compared with
  the json the framework saves.
- `test_side_by_side.py`: for every method and feature, the framework's value next to the
  adapter's value, with the largest difference.

Run from the framework folder (next to `main.py`):

    python reproducibility/test_reproducibility.py
    python reproducibility/test_side_by_side.py

Each script writes the framework outputs it compares into its own folder here
(`outputs_reproducibility_test/`, `outputs_side_by_side_test/`).
