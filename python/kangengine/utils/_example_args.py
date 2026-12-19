"""Shared App options for standalone examples."""

import argparse


def render_example_parser(description=None, *, web_viewer=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--renderer", choices=("native", "ovrtx"), default="native",
        help="Scene renderer; individual examples may require Native-only features.",
    )
    if web_viewer:
        parser.add_argument(
            "--viewer",
            choices=("local", "web", "scene"),
            default="local",
            help="Local window, streamed panels (web), or browser-rendered PBR scene (scene).",
        )
        parser.add_argument(
            "--web-root",
            default=None,
            help="Built WASM viewer directory for --viewer scene.",
        )
        parser.add_argument(
            "--host", dest="web_host", default="0.0.0.0",
            help="Web viewer listening address.",
        )
        parser.add_argument(
            "--port", dest="web_port", type=int, default=8080,
            help="Web viewer port.",
        )
    return parser


def app_options(args):
    """Return App.initialize keywords from the shared parser options."""
    options = {"renderer": args.renderer}
    if hasattr(args, "web_host"):
        options.update(viewer=args.viewer, web_host=args.web_host, web_port=args.web_port)
        options["web_root"] = args.web_root
    return options
