"""Fail-closed secret scan for artifacts that are persisted or delivered.

Findings report the file and rule name only, never the matched value.
"""
import re
import zipfile
from pathlib import Path

RULES = {
    "volc_access_key": re.compile(rb"\bAKLT[A-Za-z0-9_-]{20,}"),
    "aws_access_key": re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "private_key": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "authorization_header": re.compile(rb"(?i)\bauthorization\"?\s*[:=]\s*\"?(?:bearer|basic|aws4-hmac-sha256|tos4-hmac-sha256)\s+[A-Za-z0-9+/=._-]{8,}"),
    "signed_url_query": re.compile(rb"(?i)[?&](?:x-tos-signature|x-amz-signature|x-tos-credential|x-amz-credential|signature)=[^&\s\"']+"),
    "url_userinfo": re.compile(rb"\b[a-z][a-z0-9+.-]*://[^/\s:@\"']+:[^/\s@\"']+@"),
}
TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".yaml", ".yml", ".py", ".md", ".csv", ".log"}


def scan_bytes(payload):
    return sorted(name for name, rule in RULES.items() if rule.search(payload))


def scan_file(path, label=None):
    path = Path(path)
    label = label or path.name
    findings = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if Path(member).suffix.lower() in TEXT_SUFFIXES:
                    findings += [{"file": label + "!" + member, "rule": r} for r in scan_bytes(archive.read(member))]
    elif path.suffix.lower() in TEXT_SUFFIXES:
        findings += [{"file": label, "rule": r} for r in scan_bytes(path.read_bytes())]
    return findings


class SecretFound(ValueError):
    code = "secret_scan_failed"

    def __init__(self, findings):
        self.findings = findings
        super().__init__("secret_scan_failed")
