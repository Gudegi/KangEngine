"""Start the editor as a package or from its directory."""

if __package__:
    from .editor import main
else:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kangengine_editor.editor import main


if __name__ == "__main__":
    main()
