"""Reconstruct Table S3 (data/tables/S3_numeric.csv) from the 13-model scan in data/inputs/scanM.json."""
import argparse
import csv
import json
import math
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models import MODELS, overlap_at
from upsilon import G

MODELS_ORDER = (
    "sawA",
    "sawA_cell2",
    "saw_th0",
    "saw_e08_th60",
    "saw_e03_th120",
    "comb",
    "ladder_g0",
    "xr7",
    "xrssh",
    "chain",
    "chain_cell2",
    "chainD0",
    "chainD0_cell2",
)
R0_VALUES = (0.5, 0.8)
ELL_VALUES = (128, 256, 512, 1024)
X_POSITIVE = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
X_ALL = (0.0,) + X_POSITIVE
HEADER = ["model", "r0", "rho1_fd", "Sm", "a1", "a8", "ratio", "max_abs_residual"]


@cache
def continuum(x, r0):
    """Continuum scaling curve G_{r0}(x) with 300 Gauss-Legendre Nystrom nodes."""
    return G(x, r0, 300)


def default_input_path():
    return ROOT / "data/inputs/scanM.json"


def _residual(scan, model, r0, sm, ell, x):
    rec = scan[model, r0, ell, x]
    if min(rec["eps2p"], rec["eps2m"]) <= 0:
        raise ValueError(f"Point outside two-IDP region: {(model, r0, ell, x)}")
    return rec["S"] - sm - continuum(x, r0)


def compute_rows(records):
    scan = {
        (v["model"], float(v["r0"]), int(v["ell"]), float(v["x"])): v
        for v in records.values()
    }
    expected = len(MODELS_ORDER) * len(R0_VALUES) * len(ELL_VALUES) * len(X_ALL)
    if len(scan) != len(records) or len(scan) != expected:
        raise ValueError(
            f"Incomplete or duplicated scanM grid: got {len(scan)} unique / {len(records)} total, expected {expected}"
        )

    out = []
    for model in MODELS_ORDER:
        for r0 in R0_VALUES:
            for ell in ELL_VALUES:
                for x in X_ALL:
                    if (model, r0, ell, x) not in scan:
                        raise ValueError(f"Missing scanM entry: {(model, r0, ell, x)}")

            hk, k0 = MODELS[model](0.01, r0)
            rho1_fd = (overlap_at(hk, k0 + 0.01) - overlap_at(hk, k0 - 0.01)) / 0.02
            sm = scan[model, r0, 1024, 0.0]["S"]

            r512_1 = _residual(scan, model, r0, sm, 512, 1.0)
            r1024_1 = _residual(scan, model, r0, sm, 1024, 1.0)
            r512_8 = _residual(scan, model, r0, sm, 512, 8.0)
            r1024_8 = _residual(scan, model, r0, sm, 1024, 8.0)
            a1 = (2 * 1024 * r1024_1 - 512 * r512_1) / 1.0
            a8 = (2 * 1024 * r1024_8 - 512 * r512_8) / 8.0
            max_res = max(abs(_residual(scan, model, r0, sm, 1024, x)) for x in X_POSITIVE)

            out.append([model, r0, rho1_fd, sm, a1, a8, r512_1 / r1024_1, max_res])
    return out


def verify_against_printed(values, printed_path):
    with printed_path.open(newline="") as f:
        printed = list(csv.DictReader(f))
    if len(printed) != len(values):
        raise ValueError(f"Row count mismatch: {len(values)} vs {len(printed)}")

    diffs = []
    for idx, (row_p, row_n) in enumerate(zip(printed, values), 1):
        model, r0, rho1_fd, sm, a1, a8, ratio, max_res = row_n
        rho_fmt = "0" if abs(rho1_fd) < 1e-12 else f"{rho1_fd:+.3f}"
        sm_fmt = f"{sm:.5f}"
        a_fmt = f"{a1:.3f}, {a8:.3f}"
        ratio_fmt = f"{ratio:.4f}"
        exp = math.floor(math.log10(max_res))
        res_fmt = f"{max_res / (10 ** exp):.1f}\\times10^{{{exp}}}"

        checks = [
            ("r_0", f"{r0:g}", row_p["r_0"], r0),
            ("\\rho_1", rho_fmt, row_p["\\rho_1"], rho1_fd),
            ("S_{\\rm m}", sm_fmt, row_p["S_{\\rm m}"], sm),
            ("a(1), a(8)", a_fmt, row_p["a(1), a(8)"], (a1, a8)),
            ("ratio", ratio_fmt, row_p["ratio"], ratio),
            ("max residual", res_fmt, row_p["max residual"], max_res),
        ]
        for col, got, want, raw in checks:
            if got != want:
                diffs.append((idx, model, r0, col, got, want, raw))
    return diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default_input_path())
    parser.add_argument("--output", type=Path, default=ROOT / "data/tables/S3_numeric.csv")
    parser.add_argument("--printed", type=Path, default=ROOT / "data/tables/S3.csv")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare rounded values against data/tables/S3.csv and print any differences.",
    )
    args = parser.parse_args()

    records = json.loads(args.input.read_text())
    values = compute_rows(records)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(values)

    if args.verify:
        diffs = verify_against_printed(values, args.printed)
        print(f"Verified {len(values)} rows (156 numeric cells) against {args.printed.relative_to(ROOT)}:")
        if not diffs:
            print("  0 differences.")
        else:
            print(f"  {len(diffs)} cell difference(s):")
            for idx, model, r0, col, got, want, raw in diffs:
                print(f"  row {idx:2d} ({model}, r0={r0:g}) {col}: direct={got!r} vs printed={want!r} (raw={raw})")


if __name__ == "__main__":
    main()
