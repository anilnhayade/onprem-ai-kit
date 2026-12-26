# Releasing onprem-ai-kit

This document is the release process. Do not publish or push a version tag until the owner approves.

Merging a pull request does **not** publish the package. The `Release` workflow runs only when a `v*` tag is pushed.

## Requirements

- A **public** GitHub repository if you want PyPI provenance
- A PyPI account that will own `onprem-ai-kit`
- A **pending trusted publisher** on PyPI, added **before the first tag**

PyPI Trusted Publishing uses GitHub OIDC. The release job requests `id-token: write`. No long-lived PyPI token is stored in the repository.

## Add the pending trusted publisher (owner, before the first tag)

The package does not exist on PyPI yet. Create a pending publisher:

1. Sign in at [pypi.org](https://pypi.org).
2. Open **Your projects → Publishing**, or go to [https://pypi.org/manage/account/publishing/](https://pypi.org/manage/account/publishing/).
3. Add a **pending** GitHub publisher:
   - PyPI project name: `onprem-ai-kit`
   - Owner: `anilnhayade`
   - Repository: `onprem-ai-kit`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
4. Save it. The pending publisher expires if the first successful publish does not happen in time; recreate it if needed.

Do this **before** pushing `v0.1.0`. The first tag is what creates the PyPI project.

## Launch-day flow

1. Make the repository public, if it is still private.
2. Confirm the pending trusted publisher is in place.
3. Confirm `pyproject.toml` and `src/onprem_ai_kit/version.py` say `0.1.0`.
4. Push a version tag from the approved `main` commit:

```bash
git checkout main
git pull origin main
git tag v0.1.0
git push origin v0.1.0
```

5. GitHub Actions runs `.github/workflows/release.yml`. It builds with `python -m build` and publishes with `pypa/gh-action-pypi-publish`.
6. Confirm `pipx install onprem-ai-kit` installs `0.1.0`.

## Manual fallback

Only after the owner approves, from a clean checkout of the tagged commit:

```bash
python -m pip install build
python -m build
```

Upload with a trusted publisher or a PyPI token that the owner controls. Do not commit tokens.

## What this workflow will not do

- It will not run on merge to `main`.
- It will not enable GitHub Pages.
- It will not change repository visibility.
