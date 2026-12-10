# Adapter base

Shared code for all model adapters: reading the input and writing one
`layer_<n>/embeddings.npz` per layer ([contract](../README.md)).
An adapter subclasses it and implements only its model-specific part. At the moment, it depends only on numpy and pandas.

Each model installs it into its own environment, in
`models/<name>/pyproject.toml`:

```toml
dependencies = ["adapter-base", ...]

[tool.uv.sources]
adapter-base = { path = "../_adapter_base", editable = true }
```

It lives in `models/` with a leading `_`, like `_template/`, so
`shared/check_structure.py` doesn't treat it as a model.
