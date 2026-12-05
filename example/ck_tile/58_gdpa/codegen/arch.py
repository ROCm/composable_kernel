# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from dataclasses import dataclass


@dataclass(frozen=True)
class ArchTrait:
    """A GPU architecture family: the device-pass guard of its instances, the run-time
    check of the device name, its ck_tile tag type and the instance file suffix."""

    name: str

    @property
    def preprocessor_check(self) -> str:
        return f"defined(__{self.name}__)"

    @property
    def device_name_check(self) -> str:
        return f'device_name.compare(0, {len(self.name)}, "{self.name}") == 0'

    @property
    def tag(self) -> str:
        return f"ck_tile::{self.name}_t"

    @property
    def filename_suffix(self) -> str:
        return f"_{self.name}"


# GDPA's kernels are gfx1250 only (the TDM pipelines)
GFX125 = ArchTrait("gfx125")


def has_gfx125(targets) -> bool:
    return any(t.startswith("gfx125") for t in targets)
