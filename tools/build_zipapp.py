"""Build the standalone CLI from the same package used for the wheel."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "lossroute"
ENTRY = b"from lossroute.cli import main\nraise SystemExit(main())\n"


def build(output, *, forecast=False):
    files = {"__main__.py": ENTRY, "LICENSE": (ROOT / "LICENSE").read_bytes()}
    if forecast:
        files["forecast_check.py"] = (ROOT / "examples/field/forecast_check.py").read_bytes()
        files["__main__.py"] = b"from forecast_check import main\nraise SystemExit(main())\n"
    for path in PACKAGE.iterdir():
        if path.suffix == ".py" or path.name in {"py.typed", "viewer.html"}:
            files[f"lossroute/{path.name}"] = path.read_bytes()
    output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(output, "w") as archive:
        for name, data in sorted(files.items()):
            # A fixed timestamp, mode and order keep the archive reproducible.
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", action="store_true", help="build the CSV example")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    name = "lossroute-forecast.pyz" if args.forecast else "lossroute.pyz"
    output = args.out or ROOT / "dist" / name
    build(output, forecast=args.forecast)
    print(output)
