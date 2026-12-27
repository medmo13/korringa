"""Command-line entry point for Taris (``taris`` / ``python -m taris``)."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Sequence

import taris


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"taris {taris.__version__}")
    return 0


def _cmd_info(_args: argparse.Namespace) -> int:
    print(f"Taris version : {taris.__version__}")
    print(f"Library ver   : {taris.version()}")
    has_gpu = taris.gpu_available()
    print(f"CUDA GPU      : {has_gpu}")
    if has_gpu:
        info = taris.gpu_device_info()
        print(
            f"  Device      : {info.get('name', 'unknown')} (SM {info.get('sm_major', '?')}.{info.get('sm_minor', '?')})"
        )
        print(f"  VRAM (MiB)  : {info.get('vram_mb', '?')}")
    for pkg in ("ase", "h5py", "scipy", "PIL", "textual"):
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
        except ImportError:
            ver = "not installed"
        print(f"  {pkg:12s}: {ver}")
    return 0


def _cmd_tui(args: argparse.Namespace) -> int:
    try:
        from taris.tui import run_tui
    except ImportError:
        print('Optional TUI dependency missing. Install with: pip install "taris[tui]"', file=sys.stderr)
        return 1
    try:
        run_tui(structure_path=args.structure, preset=args.preset)
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _cmd_nomad(args: argparse.Namespace) -> int:
    from taris.io import nomad as nomad_io

    action = args.nomad_command
    if action == "schema":
        out = nomad_io.write_nomad_schema(args.output)
        print(f"Wrote NOMAD Metainfo schema: {out}")
        return 0
    if action == "parse":
        parser = nomad_io.TarisNomadParser()
        if not parser.is_mainfile(args.input):
            print(f"Not a valid Taris HDF5 archive: {args.input}", file=sys.stderr)
            return 1
        arc = parser.parse(args.input)
        out = (
            pathlib.Path(args.output)
            if args.output
            else pathlib.Path(args.input).with_suffix(".archive.json")
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(arc, indent=2) + "\n", encoding="utf-8")
        print(f"Parsed {args.input} -> {out}")
        return 0
    if action == "bundle":
        entries = [(pathlib.Path(p).stem, p, None) for p in args.inputs]
        manifest = nomad_io.build_nomad_upload_bundle(
            entries,
            args.output,
            bundle_title=args.name,
            include_full_tensors=not args.compact,
        )
        print(
            f"Built NOMAD bundle: {manifest['zip_path']} ({manifest['n_entries']} entries, {manifest['zip_bytes']} bytes)"
        )
        return 0
    if action == "upload":
        base_url = (
            args.url if args.url else (nomad_io.NOMAD_TEST_API if args.test else nomad_io.NOMAD_PROD_API)
        )
        res = nomad_io.upload_to_nomad(
            args.archive,
            base_url=base_url,
            upload_name=args.name,
            publish=args.publish,
            wait=not args.no_wait,
        )
        print(
            json.dumps(
                {
                    "upload_id": res["upload_id"],
                    "base_url": res["base_url"],
                    "process_status": res["process_status"],
                    "published": res["published"],
                },
                indent=2,
            )
        )
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="taris",
        description="Taris relativistic scattering, optical self-energy, and spectroscopy CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("version", help="Print Taris version.")
    p_ver.set_defaults(func=_cmd_version)

    p_info = sub.add_parser("info", help="Print runtime, GPU, and optional dependency status.")
    p_info.set_defaults(func=_cmd_info)

    p_tui = sub.add_parser(
        "tui", help='Launch the interactive Textual TUI (requires pip install "taris[tui]").'
    )
    p_tui.add_argument(
        "--structure", type=str, default=None, help="Optional structure file (.cif, .vasp, .extxyz, .json)."
    )
    p_tui.add_argument(
        "--preset",
        choices=("ped", "xas", "leed", "aed"),
        default="ped",
        help="Initial spectroscopy preset (default: ped).",
    )
    p_tui.set_defaults(func=_cmd_tui)

    p_nomad = sub.add_parser(
        "nomad",
        help="Generate NOMAD schemas, parse Taris .h5 files, build bundles, and upload via REST API v1.",
    )
    nomad_sub = p_nomad.add_subparsers(dest="nomad_command", required=True)

    p_ns = nomad_sub.add_parser("schema", help="Write taris.schema.archive.yaml.")
    p_ns.add_argument("-o", "--output", default=nomad_schema_default(), help="Output YAML path.")
    p_ns.set_defaults(func=_cmd_nomad)

    p_np = nomad_sub.add_parser("parse", help="Parse a Taris .h5 archive into a NOMAD .archive.json.")
    p_np.add_argument("input", help="Path to a Taris .h5 file.")
    p_np.add_argument("-o", "--output", default=None, help="Output .archive.json path.")
    p_np.set_defaults(func=_cmd_nomad)

    p_nb = nomad_sub.add_parser(
        "bundle", help="Package one or more Taris .h5 files into a NOMAD upload .zip."
    )
    p_nb.add_argument("inputs", nargs="+", help="One or more Taris .h5 files.")
    p_nb.add_argument("-o", "--output", required=True, help="Output .zip path.")
    p_nb.add_argument("--name", default="Taris Spectroscopy Reference Dataset", help="Bundle title.")
    p_nb.add_argument(
        "--compact",
        action="store_true",
        help="Omit full 3D complex tensors from .archive.json (kept in .h5).",
    )
    p_nb.set_defaults(func=_cmd_nomad)

    p_nu = nomad_sub.add_parser(
        "upload", help="Upload a NOMAD .zip bundle via REST API v1 (uses $NOMAD_TOKEN)."
    )
    p_nu.add_argument("archive", help="Path to the .zip bundle.")
    p_nu.add_argument("--name", default=None, help="Upload display name in NOMAD.")
    p_nu.add_argument(
        "--test", action="store_true", help="Use NOMAD test sandbox (nomad-lab.eu/prod/v1/test/api/v1)."
    )
    p_nu.add_argument("--url", default=None, help="Custom NOMAD Oasis API v1 base URL.")
    p_nu.add_argument(
        "--publish", action="store_true", help="Publish upload automatically after processing completes."
    )
    p_nu.add_argument(
        "--no-wait", action="store_true", help="Return immediately without polling processing status."
    )
    p_nu.set_defaults(func=_cmd_nomad)
    return parser


def nomad_schema_default() -> str:
    from taris.io.nomad import NOMAD_SCHEMA_FILENAME

    return NOMAD_SCHEMA_FILENAME


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
