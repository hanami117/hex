"""Replay local dictionary and cleanup cases. Pass the Hex binary and cleanup model directory."""
import json
import subprocess
import sys

binary, model_dir = sys.argv[1:]
vocabulary = [
    "CloudSync", "GraphEngine", "MCP", "API", "IT", "US", "INLINE", "Ada Lovelace",
    {"term": "JetKit", "sounds_like": ["jet kit"]},
]
rules = [
    ("north bridge", "NorthBridge"),
    ("NorthBridge", "Wrong"),
    ("north bridge station", "StationX"),
    ("O'neil", "O'Neill"),
    ("cloudsync cli", "cloudsync"),
]
cases = [
    ("Use cloudsync with graphengine and the mcp server.", ["CloudSync", "GraphEngine", "MCP"]),
    ("Try cloud sync and graph engine.", ["CloudSync", "GraphEngine"]),
    ("Please check M C P with the A P I team.", ["MCP", "API"]),
    ("Check cloudsync’s notes on ada lovelace.", ["CloudSync’s", "Ada Lovelace"]),
    ("Keep it with us in line and set up the test.", ["it with us in line and set up"]),
    ("Try `echo cloudsync mcp` and https://cloudsync.com/api.", ["`echo cloudsync mcp`", "https://cloudsync.com/api"]),
    ("Keep the key cloudsync_api and ./cloudsync/test.csv.", ["cloudsync_api", "./cloudsync/test.csv"]),
    ("Use jet   kit on the north   bridge.", ["JetKit", "NorthBridge"]),
    ("Call o’neil after lunch.", ["O'Neill"]),
    ("Do not move North\nBridge to the other side.", ["North\nBridge"]),
    ("Please send mail to api@example.net.", ["api@example.net"]),
    ("Visit north bridges and the north bridge station.", ["north bridges", "StationX"]),
    ("I don't need an api key for all 15 devices.", ["don't", "API", "15"]),
    ("Please run cloudsync cli today.", ["run cloudsync today"]),
]
request = "".join(json.dumps(dict(
    id=i, text=text, vocabulary=vocabulary,
    replacements=[dict(matched_phrase=a, output=b) for a, b in rules],
)) + "\n" for i, (text, _) in enumerate(cases))
output = subprocess.check_output(
    [binary, "dev", "cleanup-eval", "--model-dir", model_dir],
    input=request, text=True, timeout=90,
)
rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
if len(rows) != len(cases):
    sys.exit("Incomplete cleanup replay")
for i, (row, (_, expected)) in enumerate(zip(rows, cases)):
    if row["id"] != i or row["trace"] or not all(part in row["rendered"] for part in expected):
        sys.exit(f"Case {i} failed: {row['rendered']!r}")
print(f"{len(rows)} dictionary and cleanup cases passed")
