# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT


class CppConstraint:
    """A C++ boolean expression over the dispatcher's t (traits), a (args) and num_cus;
    None is always true."""

    def __init__(self, bool_expr: str = None):
        self.bool_expr = bool_expr

    def __str__(self) -> str:
        return "true" if self.bool_expr is None else self.bool_expr

    def __and__(self, other: "CppConstraint") -> "CppConstraint":
        return CppConstraint(f"({self}) && ({other})")
