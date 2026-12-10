# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""Unit tests for the get_host_spec CLI entry point."""

import logging
import subprocess
import sys

import pytest

import gprMax.toolboxes.Utilities.get_host_spec as get_host_spec

HOST_INFO = {
    "hostname": "testhost",
    "machineID": "Generic CPU",
    "sockets": 1,
    "cpuID": "Test CPU",
    "physicalcores": 4,
    "logicalcores": 8,
    "hyperthreading": True,
    "ram": 16 * 1024**3,
    "osversion": "Linux 6.0",
}


def _stub_detection(monkeypatch):
    """Keep the CLI test off the host's real hardware."""
    monkeypatch.setattr(get_host_spec, "get_host_info", lambda: dict(HOST_INFO))
    monkeypatch.setattr(get_host_spec, "detect_cuda_gpus", lambda: [])
    monkeypatch.setattr(get_host_spec, "detect_opencl", lambda: [])
    monkeypatch.setattr(get_host_spec, "detect_metal", lambda: [])
    monkeypatch.setattr(get_host_spec, "get_terminal_width", lambda: 80)


def test_main_reports_host_and_accelerator_capabilities(monkeypatch, caplog):
    _stub_detection(monkeypatch)
    caplog.set_level(logging.INFO)

    assert get_host_spec.main([]) == 0

    output = caplog.text
    assert "testhost" in output
    assert "CPU:" in output
    assert "RAM:" in output
    assert "OpenMP threads: 4" in output
    assert "CUDA capabilities" in output
    assert "OpenCL capabilities" in output
    assert "Apple Metal capabilities" in output
    assert "Nothing detected." in output


def test_main_help_exits_cleanly_without_detecting_hardware(monkeypatch, capsys):
    def fail_detection():
        raise AssertionError("--help must not detect hardware")

    monkeypatch.setattr(get_host_spec, "get_host_info", fail_detection)

    with pytest.raises(SystemExit) as excinfo:
        get_host_spec.main(["--help"])

    assert excinfo.value.code == 0
    assert "show this help message and exit" in capsys.readouterr().out


def test_main_rejects_unknown_arguments(capsys):
    with pytest.raises(SystemExit) as excinfo:
        get_host_spec.main(["--not-an-option"])

    assert excinfo.value.code == 2
    assert "unrecognized arguments: --not-an-option" in capsys.readouterr().err


def test_module_entry_point_prints_help_when_run_as_a_module():
    result = subprocess.run(
        [sys.executable, "-m", "gprMax.toolboxes.Utilities.get_host_spec", "--help"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "show this help message and exit" in result.stdout
