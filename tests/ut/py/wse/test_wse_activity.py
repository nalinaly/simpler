# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exact WSE arithmetic/communication overlap for a synthetic dispatch."""

import json

import numpy as np
import pytest

from simpler_setup.tools.wse.activity import EVENT, analyze


def test_overlap_uses_interval_unions(tmp_path):
    # Two overlapping compute calls, plus two stores overlapping each other.
    # Arithmetic covers [10, 25). Communication covers [20, 30).
    trace = {
        "chip_swimlane_level": 2,
        "metadata": {"core_count": 4},
        "pe_records": [
            {"kind": "KERNEL_BEGIN", "monotonic_ns": 10},
            {"kind": "KERNEL_END", "monotonic_ns": 40},
            {"kind": "ROW_RETIRED"},
        ],
        "tasks": [{"block_num": 1}],
    }
    path = tmp_path / "chip_swimlane_records.json"
    path.write_text(json.dumps(trace))
    np.array([(1, 5, 4, 0, -1, 0, 0), (10, 23, 13, 0, -1, 0, 0)], dtype=EVENT).tofile(tmp_path / "0.0.bin")
    np.array([(15, 25, 4, 0, -2, 1, 0)], dtype=EVENT).tofile(tmp_path / "1.0.bin")
    np.array([(20, 28, 8, 64, 0, 2, 0)], dtype=EVENT).tofile(tmp_path / "2.0.bin")
    np.array([(24, 30, 6, 128, 0, 3, 0)], dtype=EVENT).tofile(tmp_path / "3.0.bin")
    result, lanes, traffic = analyze(tmp_path, tmp_path, bins=3)
    assert result["overlap"] == 0.5 and result["active_overlap"] == 0.3
    assert result["matrix_ns"] == 10 and result["matrix_only_overlap"] == 0.5
    assert result["store_weighted_overlap"] == 6 / 14
    assert result["arithmetic_ns"] == 15 and result["remote_ns"] == 10
    assert result["simultaneous_ns"] == 5 and result["elapsed_ns"] == 30
    assert lanes.sum(axis=(1, 2)).tolist() == [23, 14]
    assert traffic[2, 0] == 64 and traffic[3, 0] == 128 and result["remote_bytes"] == 192
    trace["dma_records"] = [{"phase": "submit"}]
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="TSTORE-only"):
        analyze(tmp_path, tmp_path)
    del trace["dma_records"]
    trace["tasks"][0]["block_num"] = 2
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(tmp_path, tmp_path)
