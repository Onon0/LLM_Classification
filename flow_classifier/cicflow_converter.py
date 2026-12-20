# This code automatically converts pcap files into csv file
# Usage:python cicflow_converter.py <target LLM e.g deepseek, gpt>
# Make sure cicflowmeter is installed. 
# You can create docker container with shared folder using following command
# docker run -it --name cicflow -v C:\capture:/data redmors/cicflowmeter:2.0.8 /bin/bash

import subprocess
from pathlib import Path
import os, sys
target = sys.argv[1]
folder = Path(f"../{target}")

for file in folder.iterdir():
    if file.is_file():
        if "pcap" not in str(file):
            continue
        result = subprocess.run(
            ["cicflowmeter", "-f", str(file), "-c", str(file).replace("pcap", "csv")],
            capture_output=True,
            text=True
        )
        print(f"{file.name}: exit={result.returncode}")
        if result.stdout:
            print(result.stdout)
            Path(f"{target}").mkdir(parents=True, exist_ok=True) 
        if result.stderr:
            print(result.stderr)

for file in folder.iterdir():
    if file.is_file():
        if "csv" not in str(file):
            continue
        if "tls" in str(file):
            result = subprocess.run(
                ["mv", str(file), f"{target}/tls/."]
            )
        else:
            result = subprocess.run(
                ["mv", str(file), f"{target}/http/."]
            )