# Launch checklist

Do not publish, tag, enable Pages, or change repository visibility until the owner approves.

Merging to `main` does not publish the package.

## Before making the repo public

- [ ] Owner reviews README, demo GIF, and comparison table
- [ ] Owner records or accepts `docs/demo.gif`
- [ ] Social preview uploaded: Settings → General → Social preview → `.github/social-preview.png`
- [ ] Topics applied from `docs/github-topics.md`
- [ ] Secret scan of git history

## Owner-approved launch steps

1. Make the repository public.
2. Add a PyPI **pending trusted publisher** for `onprem-ai-kit` / `anilnhayade` / `onprem-ai-kit` / `release.yml` / environment `pypi`. See [RELEASING.md](../RELEASING.md).
3. Enable GitHub Pages (Settings → Pages → GitHub Actions). The Pages workflow skips deploy while Pages is off.
4. Push the version tag:

```bash
git checkout main
git pull origin main
git tag v0.1.0
git push origin v0.1.0
```

## After approval

- [ ] `pipx install onprem-ai-kit` works on a clean machine
- [ ] PyPI page shows README, license, and version `0.1.0`
- [ ] Pages URL serves the browser demo
- [ ] Social preview and topics are visible on the public repo
