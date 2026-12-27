# Security Policy

## Supported Versions

Only the latest commit on the `main` branch receives security fixes.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories for `Satyamjha108/ml-experiment-tracker-cli` rather than opening a public issue. Include:

- Affected command or module path
- Reproduction steps and sample input (sanitized)
- Potential impact

## Security Notes

- This is a local Typer CLI (`ml_tracker/cli.py`) built on `scikit-learn`, `pandas`, `numpy`, and `matplotlib`.
- Only load CSV files from trusted sources. Avoid passing untrusted file paths into report output directories.
- No secrets, tokens, or network credentials are required or stored by default.
- CI runs `pip check`, `ruff check .`, and `pytest -v` on Python 3.12.
