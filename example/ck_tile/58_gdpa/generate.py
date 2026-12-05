# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# generate the GDPA kernel instances and their dispatcher

import argparse
from pathlib import Path

from codegen.ops import gdpa_fwd

HANDLERS = {"fwd": (gdpa_fwd.list_blobs, gdpa_fwd.write_blobs)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="generate", description="gen API for CK GDPA kernels"
    )
    parser.add_argument(
        "--targets", default="gfx1250", help="list of GPU targets, separated by comma."
    )
    parser.add_argument(
        "-a", "--api", default="fwd", help=f"API to generate: {', '.join(HANDLERS)}."
    )
    parser.add_argument(
        "-o", "--output_dir", help="write all the blobs into a directory"
    )
    parser.add_argument("-l", "--list_blobs", help="list all the blobs to a file")
    parser.add_argument(
        "-f",
        "--filter",
        default="",
        help="fnmatch inclusion filter on the instance names, '|' between alternatives",
    )
    args = parser.parse_args()

    targets = args.targets.split(",")
    list_handler, write_handler = HANDLERS[args.api]
    kernel_filter = args.filter or None
    if args.list_blobs is not None:
        open(args.list_blobs, "w").close()
        list_handler(targets, args.list_blobs, kernel_filter)
    else:
        output_dir = Path(args.output_dir) if args.output_dir else Path(__file__).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        write_handler(targets, output_dir, kernel_filter)
