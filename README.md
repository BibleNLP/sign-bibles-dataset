# sign-bibles-dataset
Open dataset of Sign Language Bibles

## Installing

The base install covers the retrieval-task evaluation code. Heavier parts are extras:

```
pip install -e .                    # evaluation code
pip install -e ".[dataprep]"        # DBL download, WebDataset / VideoFolder preparation
pip install -e ".[tasks]"           # retrieval and sign-spotting tasks
pip install -e ".[analysis]"        # dataset statistics
pip install -e ".[dev]"             # tests and Ruff
```

Other extras: `ocr`, `pose`, `isl`. See `pyproject.toml` for what each one pulls in.

## Tests

```
pip install -e ".[dev]"
python -m pytest
```

Some tests need `ffmpeg` and `ffprobe` on the PATH and are skipped without them.
