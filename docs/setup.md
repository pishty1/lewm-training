# Setup

## Python

Use Python `3.11` for this project.

On macOS arm64, Python `3.13` may fall back to building `labmaze` from source, which can require `bazel` and break the OGBench install path.

## Install

```zsh
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Notes

- MuJoCo and rendering dependencies may still require local machine setup.
- `torch` is included because the project already exposes a PyTorch dataset interface.
