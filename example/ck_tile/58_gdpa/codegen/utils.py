# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT


def update_file(file_path, content: str) -> None:
    """Write content to file_path unless it already holds it (an untouched file is not
    rebuilt)."""
    try:
        with open(file_path, "r") as f:
            if f.read() == content:
                return
    except FileNotFoundError:
        pass
    with open(file_path, "w") as f:
        f.write(content)
