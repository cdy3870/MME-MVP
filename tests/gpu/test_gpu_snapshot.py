"""GPU-1 snapshot: parsing `-q -x` XML and `topo -m`, with no GPU."""

from __future__ import annotations

import pytest

from migration_eval.gpu.nvidia_smi import NvidiaSmiError
from migration_eval.gpu.snapshot import parse_query_xml, parse_topo, take_snapshot

# Trimmed `nvidia-smi -q -x`: only the elements the parser reads.
QUERY_XML = """<?xml version="1.0" ?>
<nvidia_smi_log>
  <driver_version>550.54.15</driver_version>
  <cuda_version>12.4</cuda_version>
  <attached_gpus>2</attached_gpus>
  <gpu id="00000000:18:00.0">
    <product_name>NVIDIA H100 80GB HBM3</product_name>
    <uuid>GPU-aaaa</uuid>
    <minor_number>0</minor_number>
    <persistence_mode>Enabled</persistence_mode>
    <compute_mode>Exclusive_Process</compute_mode>
    <mig_mode><current_mig>Enabled</current_mig><pending_mig>Disabled</pending_mig></mig_mode>
    <mig_devices>
      <mig_device><index>0</index></mig_device>
      <mig_device><index>1</index></mig_device>
    </mig_devices>
    <fb_memory_usage><total>81559 MiB</total></fb_memory_usage>
    <pci><pci_gpu_link_info>
      <pcie_gen><max_link_gen>5</max_link_gen></pcie_gen>
      <link_widths><max_link_width>16x</max_link_width></link_widths>
    </pci_gpu_link_info></pci>
    <gpu_power_readings><current_power_limit>700.00 W</current_power_limit><max_power_limit>700.00 W</max_power_limit></gpu_power_readings>
    <max_clocks><sm_clock>1980 MHz</sm_clock><mem_clock>2619 MHz</mem_clock></max_clocks>
  </gpu>
  <gpu id="00000000:2A:00.0">
    <product_name>NVIDIA H100 80GB HBM3</product_name>
    <uuid>GPU-bbbb</uuid>
    <minor_number>1</minor_number>
    <persistence_mode>Disabled</persistence_mode>
    <compute_mode>Default</compute_mode>
    <mig_mode><current_mig>N/A</current_mig><pending_mig>N/A</pending_mig></mig_mode>
    <mig_devices>None</mig_devices>
    <fb_memory_usage><total>81559 MiB</total></fb_memory_usage>
    <gpu_power_readings><current_power_limit>N/A</current_power_limit></gpu_power_readings>
  </gpu>
</nvidia_smi_log>
"""

TOPO = (
    "\tGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\n"
    "GPU0\t X \tNV18\t0-31,64-95\t0\t\tN/A\n"
    "GPU1\tNV18\t X \t32-63,96-127\t1\t\tN/A\n"
    "\n"
    "Legend:\n"
    "\n"
    "  X    = Self\n"
    "  NV#  = Connection traversing a bonded set of # NVLinks\n"
)


def test_parse_query_xml_reads_driver_and_gpus():
    driver, cuda, gpus = parse_query_xml(QUERY_XML)
    assert (driver, cuda) == ("550.54.15", "12.4")
    assert [g.uuid for g in gpus] == ["GPU-aaaa", "GPU-bbbb"]
    assert gpus[0].memory_total_mib == 81559
    assert gpus[0].power_limit_w == 700.0
    assert gpus[0].max_power_limit_w == 700.0 and gpus[1].max_power_limit_w is None
    assert gpus[0].pcie_gen_max == 5 and gpus[0].pcie_width_max == 16


def test_parse_query_xml_reads_persistence_mode():
    _, _, gpus = parse_query_xml(QUERY_XML)
    assert [g.persistence_mode for g in gpus] == [True, False]
    na = QUERY_XML.replace("<persistence_mode>Enabled</persistence_mode>", "<persistence_mode>N/A</persistence_mode>")
    assert parse_query_xml(na)[2][0].persistence_mode is None


def test_parse_query_xml_reads_compute_and_mig_mode():
    _, _, gpus = parse_query_xml(QUERY_XML)
    assert [g.compute_mode for g in gpus] == ["Exclusive_Process", "Default"]
    assert (gpus[0].mig_mode, gpus[0].mig_mode_pending, gpus[0].mig_devices) == (True, False, 2)
    # No MIG on this GPU ("N/A"): unknown, not "off with zero instances".
    assert (gpus[1].mig_mode, gpus[1].mig_mode_pending, gpus[1].mig_devices) == (None, None, None)
    off = QUERY_XML.replace("<current_mig>Enabled</current_mig>", "<current_mig>Disabled</current_mig>").replace(
        "<mig_device><index>0</index></mig_device>", "").replace("<mig_device><index>1</index></mig_device>", "")
    assert (parse_query_xml(off)[2][0].mig_mode, parse_query_xml(off)[2][0].mig_devices) == (False, 0)


def test_parse_query_xml_maps_na_and_missing_to_none():
    _, _, gpus = parse_query_xml(QUERY_XML)
    assert gpus[1].power_limit_w is None
    assert gpus[1].max_sm_clock_mhz is None


def test_parse_topo_links_and_affinity():
    topo = parse_topo(TOPO)
    assert topo.links["GPU0"]["GPU1"] == "NV18"
    assert topo.cpu_affinity["GPU1"] == "32-63,96-127"
    assert topo.numa_affinity == {"GPU0": "0", "GPU1": "1"}


def test_parse_topo_rejects_unknown_layout():
    with pytest.raises(ValueError):
        parse_topo("something else entirely\n")


def test_parse_topo_strips_escape_codes_and_keeps_nic_columns():
    topo = (
        "\t\x1b[4mGPU0\tGPU1\tNIC0\tCPU Affinity\tNUMA Affinity\x1b[0m\n"
        "GPU0\t X \tSYS\tPIX\t0-31\t0\n"
        "GPU1\tSYS\t X \tSYS\t32-63\t1\n"
        "NIC0\tPIX\tSYS\t X \n"
        "\n"
        "Legend:\n"
    )
    parsed = parse_topo(topo)
    assert set(parsed.links) == {"GPU0", "GPU1"}
    assert parsed.links["GPU0"] == {"GPU1": "SYS", "NIC0": "PIX"}
    assert parsed.cpu_affinity == {"GPU0": "0-31", "GPU1": "32-63"}


def test_take_snapshot_keeps_raw_text_when_topo_unparseable():
    def run(args):
        return QUERY_XML if list(args) == ["-q", "-x"] else "garbled"

    snap = take_snapshot(run)
    assert snap.topology is None
    assert snap.raw_topo == "garbled"


def test_take_snapshot_survives_topo_command_failing():
    def run(args):
        if list(args) == ["topo", "-m"]:
            raise NvidiaSmiError("topo not supported")
        return QUERY_XML

    snap = take_snapshot(run)
    assert snap.topology is None and len(snap.gpus) == 2


def test_take_snapshot_fails_on_bad_xml():
    with pytest.raises(NvidiaSmiError, match="-q -x"):
        take_snapshot(lambda args: "not xml")


def test_compute_capability_is_read_when_the_driver_reports_it():
    from migration_eval.gpu.snapshot import COMPUTE_CAP_ARGS, parse_compute_caps

    assert parse_compute_caps("0, 8.9\n1, 8.9\n") == {0: 8.9, 1: 8.9}
    assert parse_compute_caps("0, [N/A]\ngarbage\n") == {}

    def run(args):
        return "0, 9.0\n1, 8.0\n" if tuple(args) == COMPUTE_CAP_ARGS else QUERY_XML

    snap = take_snapshot(run)
    assert [g.compute_capability for g in snap.gpus] == [9.0, 8.0]


def test_compute_capability_query_is_read_only():
    from migration_eval.gpu.commands import check_read_only
    from migration_eval.gpu.snapshot import COMPUTE_CAP_ARGS

    check_read_only(["nvidia-smi", *COMPUTE_CAP_ARGS])
