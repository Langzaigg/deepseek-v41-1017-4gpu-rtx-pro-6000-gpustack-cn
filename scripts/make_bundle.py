#!/usr/bin/env python3
"""Build a deterministic offline GPUStack and standalone upgrade ZIP from an explicit allowlist."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "dsv41-1214-offline-1.2.0"
FILES = [".dockerignore", "Dockerfile", "launch.py", "LICENSE", "PROVENANCE.txt", "vendor-lock.json",
         "deploy-docker.sh", "download-model.sh", "scripts/deploy.py", "scripts/standalone.py",
         "profiles/ram-4gpu.json", "checkpoint-1214.json", "deploy.sh",
         "gpustack/backend.json", "gpustack/backend.yaml", "gpustack/model.env", "gpustack/model.json",
         "README.md", "UPGRADE-1214.md", "standalone/README.md", "scripts/offline_upgrade.py",
         "scripts/check_api.py"]


def payloads(root=ROOT):
    files = {name: (root / name).read_bytes() for name in FILES}
    for name, expected in json.loads(files["vendor-lock.json"])["files"].items():
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Vendor hash mismatch: {name}")
        files[name] = data
    files["WEIGHTS-1214.sha256"] = "".join(
        f"{meta['sha256']}  {name}\n" for name, meta in json.loads(files["checkpoint-1214.json"]).items()
    ).encode()
    files[".gitignore"] = b".state/\n.venv*/\n__pycache__/\n*.pyc\n*.key\n.env*\nmodels/\ncache/\n"
    # Normalize only authored text; retain byte-identical third-party sources/licenses.
    for name in files:
        if not name.startswith(("adapter/", "runtime/", "licenses/")):
            files[name] = files[name].replace(b"\r\n", b"\n")
    files["SHA256SUMS.txt"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    return files


def build(output, root=ROOT):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(payloads(root).items()):
            entry = zipfile.ZipInfo(f"{NAME}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, data)
    return hashlib.sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    output = ROOT / "packages" / f"{NAME}.zip"
    digest = build(output)
    previous = output.parent / "deepseek-v41-1017-4gpu-docker-cn-1.1.0.zip"
    hashes = f"{digest}  {output.name}\n"
    if previous.is_file():
        hashes += f"{hashlib.sha256(previous.read_bytes()).hexdigest()}  {previous.name}\n"
    (output.parent / "SHA256SUMS.txt").write_text(hashes, encoding="utf-8", newline="\n")
    print(f"{output.name}\nSHA256 {digest}")
