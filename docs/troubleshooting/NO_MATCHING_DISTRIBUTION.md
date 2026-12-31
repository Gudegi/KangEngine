# No matching distribution

Compare your Python version and platform with the [supported wheels](../getting_started/SUPPORT.md).

```bash
python -m pip debug --verbose
python -c "import sys, platform as p; print(sys.version, p.system(), p.release(), p.machine(), p.libc_ver())"
```

- Check for Python 3.12.
- On macOS 26+ with Apple Silicon, check that Python reports `arm64`.
- On Linux, check for `x86_64` and glibc 2.39+.

**Check the fix** by repeating [installation](../getting_started/INSTALLATION.md)
and confirming the version and import path.

## Linux import fails

When installation succeeds but shared libraries fail to load, run
`python -m pip check` and `nvidia-smi`. Compare the missing library
in the traceback with the installed CUDA runtime and PhysX GPU packages.
Use driver 580+ for the CUDA 13 wheel, then reinstall with dependencies
in a fresh environment. **Check the fix** with [Verify Installation](../getting_started/VERIFY_INSTALLATION.md)
before opening a viewer.

[All symptoms](INDEX.md)
