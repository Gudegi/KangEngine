# Verify Installation

Run these checks in your KangEngine environment.

```bash
python -c "from importlib.metadata import version; import kangengine as ke; print(version('kangengine'), ke.__file__, ke.scene.has_usd_support())"
uv pip check
```

**Expected output for the PyPI wheel**

- The installed KangEngine version
- Package path under `site-packages`
- OpenUSD support `True` (optional in source builds)

## Open a window

Save and run the complete [Hello App](HELLO_APP.md) example. Expect an orange
cube on a ground plane.

## Common problems

- [No matching distribution](../troubleshooting/NO_MATCHING_DISTRIBUTION.md)
- [Linux import fails](../troubleshooting/NO_MATCHING_DISTRIBUTION.md#linux-import-fails)
- [No window opens](../troubleshooting/BLANK_VIEWPORT.md#no-window-opens)
- [All symptoms](../troubleshooting/INDEX.md)

For source builds, `make validate_python_api` rebuilds and checks the Python extension.
