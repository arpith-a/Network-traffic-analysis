"""
src/nta/capture/simulator.py
----------------------------
Deterministic, reproducible offline network traffic and attack synthesizer.

This module generates realistic network packet streams (.pcap) using Scapy
strictly within isolated RFC 1918 private subnets (10.0.0.0/8, 172.16.0.0/12,
192.168.0.0/16). It produces test vectors for:
1. Normal traffic (HTTP/HTTPS handshakes, DNS queries, ICMP pings).
2. Port Scan (nmap-style horizontal SYN scan across multiple ports).
3. SYN Flood (hping3-style high-rate unacknowledged TCP SYNs).
4. Bandwidth Hog (iperf3-style sustained congestion, TCP retransmissions, jitter).
5. Suspicious Connections (C2/backdoor probes to flagged ports with RSTs).

Ethical Use Warning:
--------------------
These simulation functions are strictly intended for offline .pcap synthesis,
laboratory benchmarking, and local intrusion detection testing. NEVER use these
techniques or tools against networks, systems, or hosts without explicit,
authorized permission.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from scapy.layers.dns import DNS, DNSQR, DNSRR
from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.packet import Packet, Raw
from scapy.utils import wrpcap

from nta.logger import get_logger

logger = get_logger("nta.capture.simulator")

# Reference private lab IP addresses (RFC 1918)
DEFAULT_CLIENT_IP = "192.168.10.15"
DEFAULT_GW_DNS_IP = "192.168.10.1"
DEFAULT_WEB_SERVER_IP = "192.168.10.20"
DEFAULT_FILE_SERVER_IP = "192.168.10.30"
DEFAULT_SCANNER_IP = "172.16.10.50"
DEFAULT_FLOODER_IP = "10.0.99.77"
DEFAULT_HOG_IP = "192.168.10.88"
DEFAULT_SUSPICIOUS_IP = "192.168.10.45"
DEFAULT_C2_IP = "10.0.50.9"

# Common service ports scanned by nmap
SCAN_PORTS = [
    21, 22, 23, 25, 53, 80, 110, 135, 139, 143,
    443, 445, 993, 995, 1433, 1521, 3306, 3389, 5432, 5900,
    8000, 8080, 8443, 8888, 9000, 9200, 27017, 50000, 50001, 50002,
]


def generate_normal_traffic_packets(
    base_ts: float = 1700000000.0,
    n_http: int = 5,
    n_dns: int = 5,
    n_ping: int = 5,
    client_ip: str = DEFAULT_CLIENT_IP,
    web_server_ip: str = DEFAULT_WEB_SERVER_IP,
    gw_dns_ip: str = DEFAULT_GW_DNS_IP,
) -> List[Packet]:
    """
    Generate realistic normal background traffic packets.

    Includes:
    - HTTP/HTTPS TCP transactions (3-way handshake, request, response, 4-way teardown).
    - DNS UDP query and response pairs.
    - ICMP Echo Request and Echo Reply ping pairs.

    Args:
        base_ts: Epoch timestamp for the start of normal traffic.
        n_http: Number of distinct HTTP TCP sessions to synthesize.
        n_dns: Number of DNS query/response transactions.
        n_ping: Number of ICMP ping request/reply pairs.
        client_ip: Source client IP address.
        web_server_ip: Destination web server IP address.
        gw_dns_ip: Gateway / DNS resolver IP address.

    Returns:
        List of Scapy Packet instances with timestamps set.
    """
    packets: List[Packet] = []

    # 1. HTTP TCP Flows
    for i in range(n_http):
        sport = 50000 + i
        dport = 80 if i % 2 == 0 else 443
        t = base_ts + i * 0.40
        seq_c = 1000 + i * 10000
        seq_s = 5000 + i * 10000

        # TCP 3-Way Handshake
        syn = IP(src=client_ip, dst=web_server_ip) / TCP(sport=sport, dport=dport, flags="S", seq=seq_c)
        syn.time = t
        packets.append(syn)

        synack = IP(src=web_server_ip, dst=client_ip) / TCP(sport=dport, dport=sport, flags="SA", seq=seq_s, ack=seq_c + 1)
        synack.time = t + 0.005
        packets.append(synack)

        ack = IP(src=client_ip, dst=web_server_ip) / TCP(sport=sport, dport=dport, flags="A", seq=seq_c + 1, ack=seq_s + 1)
        ack.time = t + 0.010
        packets.append(ack)

        # HTTP Request Data
        req_data = f"GET /page_{i}.html HTTP/1.1\r\nHost: intranet.local\r\nUser-Agent: Mozilla/5.0 LabClient\r\n\r\n".encode()
        http_req = IP(src=client_ip, dst=web_server_ip) / TCP(sport=sport, dport=dport, flags="PA", seq=seq_c + 1, ack=seq_s + 1) / Raw(load=req_data)
        http_req.time = t + 0.020
        packets.append(http_req)

        # HTTP Response Data
        resp_data = f"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 38\r\n\r\n<html><body>Lab Normal Page {i}</body></html>".encode()
        http_resp = IP(src=web_server_ip, dst=client_ip) / TCP(sport=dport, dport=sport, flags="PA", seq=seq_s + 1, ack=seq_c + 1 + len(req_data)) / Raw(load=resp_data)
        http_resp.time = t + 0.040
        packets.append(http_resp)

        # TCP Teardown (FIN-ACK handshake)
        fin_c = IP(src=client_ip, dst=web_server_ip) / TCP(sport=sport, dport=dport, flags="FA", seq=seq_c + 1 + len(req_data), ack=seq_s + 1 + len(resp_data))
        fin_c.time = t + 0.060
        packets.append(fin_c)

        ack_s = IP(src=web_server_ip, dst=client_ip) / TCP(sport=dport, dport=sport, flags="A", seq=seq_s + 1 + len(resp_data), ack=seq_c + 2 + len(req_data))
        ack_s.time = t + 0.065
        packets.append(ack_s)

        fin_s = IP(src=web_server_ip, dst=client_ip) / TCP(sport=dport, dport=sport, flags="FA", seq=seq_s + 1 + len(resp_data), ack=seq_c + 2 + len(req_data))
        fin_s.time = t + 0.070
        packets.append(fin_s)

        ack_c = IP(src=client_ip, dst=web_server_ip) / TCP(sport=sport, dport=dport, flags="A", seq=seq_c + 2 + len(req_data), ack=seq_s + 2 + len(resp_data))
        ack_c.time = t + 0.075
        packets.append(ack_c)

    # 2. DNS Query / Response Pairs (UDP)
    for i in range(n_dns):
        sport = 51000 + i
        t = base_ts + 0.15 + i * 0.35
        qname = f"service{i}.corp.local"

        dns_req = (
            IP(src=client_ip, dst=gw_dns_ip)
            / UDP(sport=sport, dport=53)
            / DNS(rd=1, qd=DNSQR(qname=qname))
        )
        dns_req.time = t
        packets.append(dns_req)

        dns_resp = (
            IP(src=gw_dns_ip, dst=client_ip)
            / UDP(sport=53, dport=sport)
            / DNS(
                qr=1,
                aa=1,
                qd=DNSQR(qname=qname),
                an=DNSRR(rrname=qname, ttl=300, rdata=web_server_ip),
            )
        )
        dns_resp.time = t + 0.012
        packets.append(dns_resp)

    # 3. ICMP Echo Request / Reply Pairs
    for i in range(n_ping):
        t = base_ts + 0.25 + i * 0.30
        ping_req = (
            IP(src=client_ip, dst=gw_dns_ip)
            / ICMP(type=8, code=0, id=100, seq=i)
            / Raw(load=b"lab_ping_normal_frame")
        )
        ping_req.time = t
        packets.append(ping_req)

        ping_rep = (
            IP(src=gw_dns_ip, dst=client_ip)
            / ICMP(type=0, code=0, id=100, seq=i)
            / Raw(load=b"lab_ping_normal_frame")
        )
        ping_rep.time = t + 0.008
        packets.append(ping_rep)

    packets.sort(key=lambda p: float(getattr(p, "time", 0.0)))
    return packets


def generate_port_scan_packets(
    base_ts: float = 1700000003.0,
    attacker_ip: str = DEFAULT_SCANNER_IP,
    target_ip: str = DEFAULT_WEB_SERVER_IP,
    num_ports: int = 30,
) -> List[Packet]:
    """
    Generate an nmap-style horizontal TCP SYN port scan across multiple ports.

    Simulates an attacker probing distinct destination ports within a short
    window (~2.5s). Open services (ports 80, 443) return SYN-ACK, which the
    scanner resets (stealth scan). Closed ports respond with RST-ACK.

    Args:
        base_ts: Epoch timestamp for the start of the scan.
        attacker_ip: IP address of the simulated scanner.
        target_ip: IP address of the target host.
        num_ports: Number of distinct destination ports to probe (default 30 >= 15 threshold).

    Returns:
        List of Scapy Packet instances.
    """
    packets: List[Packet] = []
    target_ports = SCAN_PORTS[:num_ports]

    for idx, p in enumerate(target_ports):
        t = base_ts + idx * 0.08
        sport = 41000

        # Attacker SYN probe
        syn_pkt = IP(src=attacker_ip, dst=target_ip) / TCP(sport=sport, dport=p, flags="S", seq=100 + idx)
        syn_pkt.time = t
        packets.append(syn_pkt)

        if p in (80, 443):
            # Open port: target returns SYN-ACK, scanner resets
            sa_pkt = IP(src=target_ip, dst=attacker_ip) / TCP(sport=p, dport=sport, flags="SA", seq=5000, ack=101 + idx)
            sa_pkt.time = t + 0.005
            packets.append(sa_pkt)

            rst_pkt = IP(src=attacker_ip, dst=target_ip) / TCP(sport=sport, dport=p, flags="R", seq=101 + idx)
            rst_pkt.time = t + 0.010
            packets.append(rst_pkt)
        else:
            # Closed port: target returns RST-ACK
            ra_pkt = IP(src=target_ip, dst=attacker_ip) / TCP(sport=p, dport=sport, flags="RA", seq=0, ack=101 + idx)
            ra_pkt.time = t + 0.005
            packets.append(ra_pkt)

    packets.sort(key=lambda p: float(getattr(p, "time", 0.0)))
    return packets


def generate_syn_flood_packets(
    base_ts: float = 1700000006.0,
    attacker_ip: str = DEFAULT_FLOODER_IP,
    target_ip: str = DEFAULT_WEB_SERVER_IP,
    target_port: int = 80,
    num_syns: int = 45,
) -> List[Packet]:
    """
    Generate an hping3-style TCP SYN flood attack against a specific service port.

    Emits high-rate unacknowledged TCP SYN packets from distinct ephemeral
    source ports (default 45 SYNs >= 20 threshold, 0 ACKs) within ~1.8s.

    Args:
        base_ts: Epoch timestamp for the start of the SYN flood.
        attacker_ip: IP address of the attacker.
        target_ip: Target service IP address.
        target_port: Target TCP destination port (e.g. 80).
        num_syns: Total number of SYN packets to emit.

    Returns:
        List of Scapy Packet instances.
    """
    packets: List[Packet] = []

    for i in range(num_syns):
        t = base_ts + i * 0.04
        sport = 30000 + i
        syn_pkt = IP(src=attacker_ip, dst=target_ip) / TCP(
            sport=sport,
            dport=target_port,
            flags="S",
            seq=20000 + i * 10,
        )
        syn_pkt.time = t
        packets.append(syn_pkt)

    packets.sort(key=lambda p: float(getattr(p, "time", 0.0)))
    return packets


def generate_suspicious_connection_packets(
    base_ts: float = 1700000008.0,
    src_ip: str = DEFAULT_SUSPICIOUS_IP,
    dst_ip: str = DEFAULT_C2_IP,
    dst_port: int = 4444,
    num_resets: int = 12,
) -> List[Packet]:
    """
    Generate suspicious C2/backdoor probes to flagged ports resulting in resets.

    Simulates connection attempts to flagged backdoor port 4444 (Metasploit /
    Meterpreter) resulting in RST packets (default 12 resets >= 10 threshold).

    Args:
        base_ts: Epoch timestamp for the start of the suspicious activity.
        src_ip: Suspicious internal host IP.
        dst_ip: External C2 server IP address.
        dst_port: Target port flagged as suspicious (e.g. 4444).
        num_resets: Number of repeated reset probes.

    Returns:
        List of Scapy Packet instances.
    """
    packets: List[Packet] = []

    for i in range(num_resets):
        t = base_ts + i * 0.10
        sport = 55000 + i

        # Client attempt
        syn_pkt = IP(src=src_ip, dst=dst_ip) / TCP(
            sport=sport,
            dport=dst_port,
            flags="S",
            seq=1000 + i * 100,
        )
        syn_pkt.time = t
        packets.append(syn_pkt)

        # Immediate RST rejection from server
        rst_pkt = IP(src=dst_ip, dst=src_ip) / TCP(
            sport=dst_port,
            dport=sport,
            flags="R",
            seq=0,
            ack=1001 + i * 100,
        )
        rst_pkt.time = t + 0.008
        packets.append(rst_pkt)

    packets.sort(key=lambda p: float(getattr(p, "time", 0.0)))
    return packets


def generate_bandwidth_hog_packets(
    base_ts: float = 1700000010.0,
    hog_ip: str = DEFAULT_HOG_IP,
    target_ip: str = DEFAULT_WEB_SERVER_IP,
    target_port: int = 5201,
    retransmissions: int = 40,
) -> List[Packet]:
    """
    Generate an iperf3-style bulk TCP transfer causing link congestion and degradation.

    Spans 4 consecutive 10-second rolling windows (total 40 seconds) to trigger:
    1. SUSTAINED_HIGH_UTILIZATION: >= 3 consecutive windows exceeding 70% of 1 Mbps (125 KB/s).
    2. TCP_RETRANSMISSIONS: Window 2 injects 40 duplicate seq retransmissions (loss rate >= 5%).
    3. HIGH_JITTER: Window 3 injects alternating inter-arrival packet bursts (jitter std >= 50ms).
    4. HOST_BANDWIDTH_DOMINANCE: hog_ip generates >95% of all traffic, well exceeding 60% and 10KB.

    Args:
        base_ts: Epoch timestamp aligning to a 10s window boundary.
        hog_ip: IP address of the bandwidth-hogging host.
        target_ip: Destination server IP address.
        target_port: Destination TCP port (e.g. 5201 iperf3 port).
        retransmissions: Number of duplicate packets injected in window 2.

    Returns:
        List of Scapy Packet instances.
    """
    packets: List[Packet] = []
    payload_1400 = b"X" * 1400

    # -------------------------------------------------------------------------
    # Window 0 (base_ts + 0s to 10s): High Utilization Baseline
    # -------------------------------------------------------------------------
    t_w0 = base_ts
    sport_w0 = 52000
    seq_w0 = 100000

    # 3-way handshake
    p_syn = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w0, dport=target_port, flags="S", seq=seq_w0)
    p_syn.time = t_w0
    packets.append(p_syn)

    p_sa = IP(src=target_ip, dst=hog_ip) / TCP(sport=target_port, dport=sport_w0, flags="SA", seq=500000, ack=seq_w0 + 1)
    p_sa.time = t_w0 + 0.002
    packets.append(p_sa)

    p_ack = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w0, dport=target_port, flags="A", seq=seq_w0 + 1, ack=500001)
    p_ack.time = t_w0 + 0.004
    packets.append(p_ack)

    # 680 packets @ 1400B across 9.2s -> 95.2 KB/s (76.16% utilization)
    num_w0 = 680
    dt_w0 = 9.20 / num_w0
    for i in range(num_w0):
        pkt_time = t_w0 + 0.010 + i * dt_w0
        pkt_seq = seq_w0 + 1 + i * 1400
        p_data = (
            IP(src=hog_ip, dst=target_ip)
            / TCP(sport=sport_w0, dport=target_port, flags="PA", seq=pkt_seq, ack=500001)
            / Raw(load=payload_1400)
        )
        p_data.time = pkt_time
        packets.append(p_data)

    # FIN teardown at end of window
    fin_w0 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w0, dport=target_port, flags="FA", seq=seq_w0 + 1 + num_w0 * 1400, ack=500001)
    fin_w0.time = t_w0 + 9.80
    packets.append(fin_w0)

    # -------------------------------------------------------------------------
    # Window 1 (base_ts + 10s to 20s): Sustained Congestion + TCP Retransmissions
    # -------------------------------------------------------------------------
    t_w1 = base_ts + 10.0
    sport_w1 = 52001
    seq_w1 = 200000

    p_syn1 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w1, dport=target_port, flags="S", seq=seq_w1)
    p_syn1.time = t_w1
    packets.append(p_syn1)

    p_sa1 = IP(src=target_ip, dst=hog_ip) / TCP(sport=target_port, dport=sport_w1, flags="SA", seq=600000, ack=seq_w1 + 1)
    p_sa1.time = t_w1 + 0.002
    packets.append(p_sa1)

    p_ack1 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w1, dport=target_port, flags="A", seq=seq_w1 + 1, ack=600001)
    p_ack1.time = t_w1 + 0.004
    packets.append(p_ack1)

    # 600 original data packets
    num_w1 = 600
    dt_w1 = 9.0 / num_w1
    orig_packets: List[Packet] = []
    for i in range(num_w1):
        pkt_time = t_w1 + 0.010 + i * dt_w1
        pkt_seq = seq_w1 + 1 + i * 1400
        p_data = (
            IP(src=hog_ip, dst=target_ip)
            / TCP(sport=sport_w1, dport=target_port, flags="PA", seq=pkt_seq, ack=600001)
            / Raw(load=payload_1400)
        )
        p_data.time = pkt_time
        orig_packets.append(p_data)
        packets.append(p_data)

    # Inject duplicate seq retransmissions (same seq, same payload)
    # 40 retransmissions / (640 total data pkts) = 6.25% >= 5.0% threshold
    for j in range(retransmissions):
        donor = orig_packets[j * 10]
        retx_time = float(donor.time) + 0.0015
        retx_pkt = (
            IP(src=hog_ip, dst=target_ip)
            / TCP(sport=sport_w1, dport=target_port, flags="PA", seq=donor[TCP].seq, ack=600001)
            / Raw(load=payload_1400)
        )
        retx_pkt.time = retx_time
        packets.append(retx_pkt)

    fin_w1 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w1, dport=target_port, flags="FA", seq=seq_w1 + 1 + num_w1 * 1400, ack=600001)
    fin_w1.time = t_w1 + 9.80
    packets.append(fin_w1)

    # -------------------------------------------------------------------------
    # Window 2 (base_ts + 20s to 30s): Sustained Congestion + High Jitter
    # -------------------------------------------------------------------------
    t_w2 = base_ts + 20.0
    sport_w2 = 52002
    seq_w2 = 300000

    p_syn2 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w2, dport=target_port, flags="S", seq=seq_w2)
    p_syn2.time = t_w2
    packets.append(p_syn2)

    p_sa2 = IP(src=target_ip, dst=hog_ip) / TCP(sport=target_port, dport=sport_w2, flags="SA", seq=700000, ack=seq_w2 + 1)
    p_sa2.time = t_w2 + 0.002
    packets.append(p_sa2)

    p_ack2 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w2, dport=target_port, flags="A", seq=seq_w2 + 1, ack=700001)
    p_ack2.time = t_w2 + 0.004
    packets.append(p_ack2)

    # 33 bursts of 20 packets @ 0.0003s separated by 0.270s pause
    # 694 packets total, ~57ms jitter std >= 50ms, 77.7% utilization >= 70%
    curr_time = t_w2 + 0.010
    pkt_idx_w2 = 0
    for burst in range(33):
        for p_in_b in range(20):
            p_data = (
                IP(src=hog_ip, dst=target_ip)
                / TCP(sport=sport_w2, dport=target_port, flags="PA", seq=seq_w2 + 1 + pkt_idx_w2 * 1400, ack=700001)
                / Raw(load=payload_1400)
            )
            p_data.time = curr_time
            packets.append(p_data)
            pkt_idx_w2 += 1
            curr_time += 0.0003
        curr_time += 0.270

    fin_w2 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w2, dport=target_port, flags="FA", seq=seq_w2 + 1 + pkt_idx_w2 * 1400, ack=700001)
    fin_w2.time = t_w2 + 9.80
    packets.append(fin_w2)

    # -------------------------------------------------------------------------
    # Window 3 (base_ts + 30s to 40s): 4th Consecutive High Utilization Window
    # -------------------------------------------------------------------------
    t_w3 = base_ts + 30.0
    sport_w3 = 52003
    seq_w3 = 400000

    p_syn3 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w3, dport=target_port, flags="S", seq=seq_w3)
    p_syn3.time = t_w3
    packets.append(p_syn3)

    p_sa3 = IP(src=target_ip, dst=hog_ip) / TCP(sport=target_port, dport=sport_w3, flags="SA", seq=800000, ack=seq_w3 + 1)
    p_sa3.time = t_w3 + 0.002
    packets.append(p_sa3)

    p_ack3 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w3, dport=target_port, flags="A", seq=seq_w3 + 1, ack=800001)
    p_ack3.time = t_w3 + 0.004
    packets.append(p_ack3)

    num_w3 = 680
    dt_w3 = 9.20 / num_w3
    for i in range(num_w3):
        pkt_time = t_w3 + 0.010 + i * dt_w3
        pkt_seq = seq_w3 + 1 + i * 1400
        p_data = (
            IP(src=hog_ip, dst=target_ip)
            / TCP(sport=sport_w3, dport=target_port, flags="PA", seq=pkt_seq, ack=800001)
            / Raw(load=payload_1400)
        )
        p_data.time = pkt_time
        packets.append(p_data)

    fin_w3 = IP(src=hog_ip, dst=target_ip) / TCP(sport=sport_w3, dport=target_port, flags="FA", seq=seq_w3 + 1 + num_w3 * 1400, ack=800001)
    fin_w3.time = t_w3 + 9.80
    packets.append(fin_w3)

    packets.sort(key=lambda p: float(getattr(p, "time", 0.0)))
    return packets


def write_simulation_pcap(
    output_path: Union[str, Path],
    scenario: str = "combined",
    base_ts: float = 1700000000.0,
) -> Dict[str, Any]:
    """
    Synthesize and write a deterministic .pcap capture file for laboratory testing.

    Supported scenarios:
    - 'normal': Normal background traffic only (HTTP, DNS, ICMP).
    - 'port_scan': Normal traffic + nmap-style horizontal port scan.
    - 'syn_flood': Normal traffic + hping3-style high-rate TCP SYN flood.
    - 'bandwidth_hog': Normal traffic + iperf3-style 4-window congestion, retx, jitter.
    - 'suspicious': Normal traffic + C2/backdoor probes to port 4444.
    - 'combined': Complete multi-scenario sequence covering all security & bottleneck vectors.

    Args:
        output_path: Target path to write the synthesized .pcap file.
        scenario: Name of scenario to generate.
        base_ts: Starting base epoch timestamp.

    Returns:
        Summary dictionary containing output file statistics.
    """
    valid_scenarios = ("normal", "port_scan", "syn_flood", "bandwidth_hog", "suspicious", "combined")
    scenario_clean = str(scenario).strip().lower()
    if scenario_clean not in valid_scenarios:
        raise ValueError(f"Unknown scenario '{scenario}'. Must be one of {valid_scenarios}")

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    all_packets: List[Packet] = []
    scenarios_included: List[str] = []

    if scenario_clean == "normal":
        pkts_norm = generate_normal_traffic_packets(base_ts=base_ts)
        all_packets.extend(pkts_norm)
        scenarios_included.append("normal")

    elif scenario_clean == "port_scan":
        pkts_norm = generate_normal_traffic_packets(base_ts=base_ts)
        pkts_scan = generate_port_scan_packets(base_ts=base_ts + 3.0)
        all_packets.extend(pkts_norm)
        all_packets.extend(pkts_scan)
        scenarios_included.extend(["normal", "port_scan"])

    elif scenario_clean == "syn_flood":
        pkts_norm = generate_normal_traffic_packets(base_ts=base_ts)
        pkts_flood = generate_syn_flood_packets(base_ts=base_ts + 3.0)
        all_packets.extend(pkts_norm)
        all_packets.extend(pkts_flood)
        scenarios_included.extend(["normal", "syn_flood"])

    elif scenario_clean == "suspicious":
        pkts_norm = generate_normal_traffic_packets(base_ts=base_ts)
        pkts_susp = generate_suspicious_connection_packets(base_ts=base_ts + 3.0)
        all_packets.extend(pkts_norm)
        all_packets.extend(pkts_susp)
        scenarios_included.extend(["normal", "suspicious"])

    elif scenario_clean == "bandwidth_hog":
        pkts_norm = generate_normal_traffic_packets(base_ts=base_ts)
        pkts_hog = generate_bandwidth_hog_packets(base_ts=base_ts + 10.0)
        all_packets.extend(pkts_norm)
        all_packets.extend(pkts_hog)
        scenarios_included.extend(["normal", "bandwidth_hog"])

    elif scenario_clean == "combined":
        # Chronological integration across 50 seconds:
        # Window 0 [base_ts, base_ts + 10s):
        #   Normal (0..2.5s), Port Scan (3.0..5.4s), SYN Flood (6.0..7.8s), Suspicious (8.0..9.5s)
        # Windows 1, 2, 3, 4 [base_ts + 10s, base_ts + 50s):
        #   Bandwidth Hog 4 consecutive windows:
        #     W1 [10..20s]: high utilization
        #     W2 [20..30s]: high utilization + 40 TCP retransmissions
        #     W3 [30..40s]: high utilization + 57ms jitter
        #     W4 [40..50s]: sustained 4th window -> sustained congestion finding
        pkts_norm = generate_normal_traffic_packets(base_ts=base_ts)
        pkts_scan = generate_port_scan_packets(base_ts=base_ts + 3.0)
        pkts_flood = generate_syn_flood_packets(base_ts=base_ts + 6.0)
        pkts_susp = generate_suspicious_connection_packets(base_ts=base_ts + 8.0)
        pkts_hog = generate_bandwidth_hog_packets(base_ts=base_ts + 10.0)

        all_packets.extend(pkts_norm)
        all_packets.extend(pkts_scan)
        all_packets.extend(pkts_flood)
        all_packets.extend(pkts_susp)
        all_packets.extend(pkts_hog)
        scenarios_included.extend(["normal", "port_scan", "syn_flood", "suspicious", "bandwidth_hog"])

    # Ensure absolute chronological ordering
    all_packets.sort(key=lambda p: float(getattr(p, "time", 0.0)))

    # Write out PCAP file
    wrpcap(str(out_file), all_packets)

    file_size = out_file.stat().st_size
    min_t = float(all_packets[0].time) if all_packets else 0.0
    max_t = float(all_packets[-1].time) if all_packets else 0.0
    duration = max(0.0, max_t - min_t)

    logger.info(
        "Simulation PCAP written to %s (scenario=%s, packets=%d, size=%d bytes, duration=%.2fs)",
        out_file,
        scenario_clean,
        len(all_packets),
        file_size,
        duration,
    )

    return {
        "output_path": str(out_file),
        "scenario": scenario_clean,
        "packet_count": len(all_packets),
        "file_size_bytes": file_size,
        "duration_sec": round(duration, 3),
        "scenarios_included": scenarios_included,
    }
