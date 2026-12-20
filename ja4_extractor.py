import subprocess
import csv
from pathlib import Path
from collections import Counter
import sys
def extract_ja4(pcap_path):
    """Extract JA4 from a single pcap, return list of (src_ip, ja4)"""
    cmd = [
        "tshark", "-r", str(pcap_path),
        "-Y", "tls.handshake.ja4",
        "-T", "fields",
        "-e", "ip.src",
        "-e", "tls.handshake.ja4"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rows = []
    for line in result.stdout.strip().splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1]:
            rows.append((parts[0], parts[1]))
    return rows

def batch_extract(pcap_dir, output_csv=f"ja4_summary.csv"):
    pcap_dir = Path(pcap_dir)
    all_records = []
    
    for pcap in sorted(pcap_dir.glob("*.pcap*")):
        print(pcap.name)
        try:
            rows = extract_ja4(pcap)
            for src, ja4 in rows:
                all_records.append({
                    "file": pcap.name,
                    "src_ip": src,
                    "ja4": ja4
                })
            print(f"[+] {pcap.name}: {len(rows)} JA4 records")
        except subprocess.CalledProcessError as e:
            print(f"[!] {pcap.name} failed: {e.stderr}")
    
    # Write CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "src_ip", "ja4"])
        writer.writeheader()
        writer.writerows(all_records)
    
    # Print global frequency statistics
    counter = Counter(r["ja4"] for r in all_records)
    print(f"\n=== Top JA4 fingerprints ({len(counter)} unique) ===")
    for ja4, count in counter.most_common(20):
        print(f"{count:6d}  {ja4}")
    with open(f"{pcap_dir}/ja4.txt", "w", encoding="utf-8") as file:
        file.write(f"\n=== Top JA4 fingerprints ({len(counter)} unique) ===\n")
        for ja4, count in counter.most_common(20):
            file.write(f"{count:6d}  {ja4}\n") 
    return all_records

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_ja4.py <target e.g deepseek, gpt>")
        sys.exit()

    target = sys.argv[1]
    batch_extract(f"{target}/", output_csv=f"{target}/ja4_summary.csv")  # Modify to your pcap directory