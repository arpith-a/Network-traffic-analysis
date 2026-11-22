"""
tests/test_simulation.py
------------------------
Automated test suite for Phase 11 Safe Lab Attack Simulator, multi-scenario PCAP
synthesis, hybrid detection verification, bottleneck findings, and headless dashboard.
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any, Dict

import pytest
from scapy.layers.inet import ICMP, IP, TCP, UDP

from nta.capture.simulator import (
    DEFAULT_CLIENT_IP,
    DEFAULT_FLOODER_IP,
    DEFAULT_HOG_IP,
    DEFAULT_SCANNER_IP,
    DEFAULT_SUSPICIOUS_IP,
    generate_bandwidth_hog_packets,
    generate_normal_traffic_packets,
    generate_port_scan_packets,
    generate_suspicious_connection_packets,
    generate_syn_flood_packets,
    write_simulation_pcap,
)
from nta.dashboard.helpers import run_pcap_hybrid_pipeline
from scripts.simulate_attacks import main as simulate_main


def _is_loopback_available() -> bool:
    """Check if loopback TCP sockets can connect in the current sandbox environment."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.settimeout(0.3)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        c.settimeout(0.3)
        c.connect(("127.0.0.1", port))
        conn, _ = s.accept()
        conn.close()
        return True
    except Exception:
        return False
    finally:
        c.close()
        s.close()


class TestPacketGenerators:
    """Unit tests for individual Scapy packet generator functions."""

    def test_normal_traffic_packets(self) -> None:
        pkts = generate_normal_traffic_packets(base_ts=1700000000.0, n_http=3, n_dns=3, n_ping=3)
        assert len(pkts) > 0
        # Verify strict ascending timestamps
        times = [float(p.time) for p in pkts]
        assert times == sorted(times)
        # Verify presence of TCP, UDP, and ICMP
        protocols = {p[IP].proto for p in pkts if IP in p}
        assert 6 in protocols   # TCP
        assert 17 in protocols  # UDP
        assert 1 in protocols   # ICMP

    def test_port_scan_packets(self) -> None:
        pkts = generate_port_scan_packets(base_ts=1700000003.0, num_ports=20)
        assert len(pkts) >= 20
        # Verify scanner IP and closed-port RST responses
        syn_pkts = [p for p in pkts if TCP in p and p[TCP].flags == "S"]
        rst_pkts = [p for p in pkts if TCP in p and "R" in str(p[TCP].flags)]
        assert len(syn_pkts) == 20
        assert len(rst_pkts) > 0

    def test_syn_flood_packets(self) -> None:
        pkts = generate_syn_flood_packets(base_ts=1700000006.0, num_syns=30)
        assert len(pkts) == 30
        for p in pkts:
            assert p[IP].src == DEFAULT_FLOODER_IP
            assert p[TCP].flags == "S"
            assert p[TCP].dport == 80

    def test_suspicious_connection_packets(self) -> None:
        pkts = generate_suspicious_connection_packets(base_ts=1700000008.0, dst_port=4444, num_resets=12)
        assert len(pkts) == 24  # 12 SYNs + 12 RSTs
        rst_pkts = [p for p in pkts if TCP in p and p[TCP].flags == "R"]
        assert len(rst_pkts) == 12

    def test_bandwidth_hog_packets(self) -> None:
        pkts = generate_bandwidth_hog_packets(base_ts=1700000010.0, retransmissions=20)
        assert len(pkts) > 2000
        hog_pkts = [p for p in pkts if IP in p and p[IP].src == DEFAULT_HOG_IP]
        assert len(hog_pkts) > 1900


class TestSimulationScenariosE2E:
    """End-to-end integration tests verifying attack and bottleneck detection per scenario."""

    def test_scenario_normal(self, tmp_path: Path) -> None:
        pcap_path = tmp_path / "normal.pcap"
        stats = write_simulation_pcap(pcap_path, scenario="normal")
        assert pcap_path.exists()
        assert stats["packet_count"] > 0

        res = run_pcap_hybrid_pipeline(pcap_path)
        # Normal traffic should yield 0 CRITICAL or HIGH alerts
        crit_high = [
            r for r in res["alert_summary"]["emitted_records"]
            if r.get("severity") in ("CRITICAL", "HIGH")
        ]
        assert len(crit_high) == 0
        # And 0 bottleneck findings
        assert len(res["bottleneck_result"]["findings"]) == 0

    def test_scenario_port_scan(self, tmp_path: Path) -> None:
        pcap_path = tmp_path / "port_scan.pcap"
        write_simulation_pcap(pcap_path, scenario="port_scan")
        res = run_pcap_hybrid_pipeline(pcap_path)

        verdicts = {r.get("verdict") for r in res["alert_summary"]["emitted_records"]}
        alert_keys = {r.get("alert_key") for r in res["alert_summary"]["emitted_records"]}
        assert "PORT_SCAN" in verdicts or any("PORT_SCAN" in k for k in alert_keys)

        # Verify severity is HIGH
        ps_alerts = [r for r in res["alert_summary"]["emitted_records"] if "PORT_SCAN" in r.get("alert_key", "")]
        assert any(r.get("severity") == "HIGH" for r in ps_alerts)

    def test_scenario_syn_flood(self, tmp_path: Path) -> None:
        pcap_path = tmp_path / "syn_flood.pcap"
        write_simulation_pcap(pcap_path, scenario="syn_flood")
        res = run_pcap_hybrid_pipeline(pcap_path)

        sf_alerts = [r for r in res["alert_summary"]["emitted_records"] if "SYN_FLOOD_DOS" in r.get("alert_key", "")]
        assert len(sf_alerts) >= 1
        assert sf_alerts[0]["severity"] == "CRITICAL"
        assert sf_alerts[0]["confidence"] >= 0.80

    def test_scenario_suspicious(self, tmp_path: Path) -> None:
        pcap_path = tmp_path / "suspicious.pcap"
        write_simulation_pcap(pcap_path, scenario="suspicious")
        res = run_pcap_hybrid_pipeline(pcap_path)

        susp_alerts = [r for r in res["alert_summary"]["emitted_records"] if "SUSPICIOUS_CONNECTION" in r.get("alert_key", "")]
        assert len(susp_alerts) >= 1

    def test_scenario_bandwidth_hog(self, tmp_path: Path) -> None:
        pcap_path = tmp_path / "bandwidth_hog.pcap"
        write_simulation_pcap(pcap_path, scenario="bandwidth_hog")
        res = run_pcap_hybrid_pipeline(pcap_path)

        findings = res["bottleneck_result"]["findings"]
        indicator_types = {f.indicator_type for f in findings}

        # Verify all 4 bottleneck indicators
        assert "SUSTAINED_HIGH_UTILIZATION" in indicator_types
        assert "TCP_RETRANSMISSIONS" in indicator_types
        assert "HIGH_JITTER" in indicator_types
        assert "HOST_BANDWIDTH_DOMINANCE" in indicator_types

    def test_scenario_combined_pipeline(self, tmp_path: Path) -> None:
        pcap_path = tmp_path / "combined.pcap"
        stats = write_simulation_pcap(pcap_path, scenario="combined")
        assert stats["file_size_bytes"] < 5 * 1024 * 1024  # Strict < 5 MB limit

        res = run_pcap_hybrid_pipeline(pcap_path)
        alert_keys = {r.get("alert_key") for r in res["alert_summary"]["emitted_records"]}
        findings = {f.indicator_type for f in res["bottleneck_result"]["findings"]}

        # Both security alerts and bottleneck findings fired
        assert any("PORT_SCAN" in k for k in alert_keys)
        assert any("SYN_FLOOD_DOS" in k for k in alert_keys)
        assert "SUSTAINED_HIGH_UTILIZATION" in findings
        assert "TCP_RETRANSMISSIONS" in findings
        assert "HIGH_JITTER" in findings
        assert "HOST_BANDWIDTH_DOMINANCE" in findings


class TestSimulationCLIAndReporting:
    """Tests verifying the simulate_attacks CLI and multi-format report exports."""

    def test_cli_generate_only(self, tmp_path: Path) -> None:
        pcap_path = tmp_path / "gen_only.pcap"
        rc = simulate_main([
            "--scenario", "normal",
            "--output-pcap", str(pcap_path),
            "--generate-only",
        ])
        assert rc == 0
        assert pcap_path.exists()
        assert pcap_path.stat().st_size > 0

    def test_cli_combined_with_reports(self, tmp_path: Path) -> None:
        pcap_path = tmp_path / "cli_combined.pcap"
        report_dir = tmp_path / "reports"
        rc = simulate_main([
            "--scenario", "combined",
            "--output-pcap", str(pcap_path),
            "--report-dir", str(report_dir),
        ])
        assert rc == 0
        assert pcap_path.exists()

        # Verify reports generated
        html_report = report_dir / "lab_simulation_combined_report.html"
        pdf_report = report_dir / "lab_simulation_combined_report.pdf"
        csv_report = report_dir / "lab_simulation_combined_report.csv"

        assert html_report.exists() and html_report.stat().st_size > 50000
        assert pdf_report.exists() and pdf_report.stat().st_size > 10000
        assert csv_report.exists() and csv_report.stat().st_size > 100


class TestSimulationStreamlitAppTest:
    """Headless Streamlit AppTest verification loading simulation data."""

    def test_streamlit_app_with_simulation(self) -> None:
        if not _is_loopback_available():
            pytest.skip("Loopback socket connection unavailable in current sandbox.")

        from streamlit.testing.v1 import AppTest

        app_path = (Path(__file__).resolve().parent.parent / "src" / "nta" / "dashboard" / "app.py").resolve()
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run(timeout=60)

        assert not at.exception, f"Streamlit app threw exception: {at.exception}"
        assert len(at.tabs) == 6

        # Switch to PCAP Replay mode
        at.sidebar.selectbox[0].select("PCAP Replay & Hybrid IDS").run()
        assert not at.exception
        assert len(at.tabs) == 6
