#!/usr/bin/env python3
"""Create a new 1214 image entirely from an existing 1017 image on this daemon."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import deploy as core

ROOT = Path(__file__).resolve().parents[1]
BASES = ("dsv41-1017-sm120:20261020", "dsv41-1017-gpustack-cn:1.0.0")
RUNTIME = "runtime/flash_mla_sm120.py"
MLA = "/sgl-workspace/sglang/python/sglang/kernels/ops/attention/flash_mla_sm120.py"
DEST = {RUNTIME: MLA, "launch.py": "/opt/dsv41/launch.py",
        "checkpoint-1214.json": "/opt/dsv41/checkpoint-1214.json"}
# Execute only the standard library. No GPU access, model mounts, or network required.
PROBE = """
import sys, json, hashlib, ctypes
from pathlib import Path
for name, expected in json.loads(sys.argv[1]).items():
    data = Path(name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit("Image file mismatch: " + name)
    if name.endswith(".py"):
        compile(data, name, "exec")
ctypes.CDLL("/opt/dsv41/adapter/librow_store.so")
print("Image file checks passed")
"""


def verify_files(image_id, lock, *, patched):
    hashes = {"/opt/dsv41/" + f: meta["sha256"] for f, meta in lock["files"].items()
              if f.startswith("adapter/")}
    if patched:
        hashes.update({path: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                       for name, path in DEST.items()})
    else:
        hashes[MLA] = lock["files"][RUNTIME]["previous_sha256"]
    core.run(["docker", "run", "--rm", "--pull=never", "--network=none",
              "--entrypoint", "python3", image_id, "-I", "-B", "-c", PROBE, json.dumps(hashes)])


def check_image(info, lock, *, patched):
    config = info["Config"]
    labels = config.get("Labels") or {}
    if (info.get("Os") != "linux" or info.get("Architecture") != "amd64"
            or labels.get("deployment.recipe.revision") != lock["commit"]
            or config.get("Entrypoint") != ["python3", "-u", "/opt/dsv41/launch.py"]
            or config.get("Cmd")):
        raise core.DeployError("镜像平台、入口或来源不匹配，请使用原始 1017 自定义镜像。")
    if patched:
        if (labels.get("deployment.bundle.sha256") != core.recipe_hash()
                or labels.get("deployment.sm120.prefill") != lock["files"][RUNTIME]["commit"]):
            raise core.DeployError("1214 镜像标签与本包不符，拒绝覆盖。")
        env = dict(item.split("=", 1) for item in config.get("Env", []) if "=" in item)
        if any(env.get(k) != v for k, v in core.load_profile().items()):
            raise core.DeployError("新镜像默认环境变量不匹配。")
    verify_files(info["Id"], lock, patched=patched)


def upgrade(base=None, check_only=False):
    lock = core.vendor_check()
    target = core.inspect_image(core.IMAGE)
    if target:
        check_image(target, lock, patched=True)
        core.log(f"已存在且校验通过，复用 {core.IMAGE}  {target['Id']}")
        return
    if base and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./:@_-]*", base):
        raise core.DeployError("请用 --base 指定有效的本地镜像名或 ID。")
    for name in ([base] if base else BASES):
        source = core.inspect_image(name)
        if source:
            break
    else:
        raise core.DeployError("本地未找到 1017 镜像，请检查 Docker 权限、daemon 和标签，或先 docker load。")
    check_image(source, lock, patched=False)
    core.log(f"1017 来源检查通过 {name}  {source['Id']}")
    if check_only:
        return
    # Never copy out of or commit a running GPUStack container. This container is
    # created directly from the immutable image ID, without mounts or credentials.
    create = ["docker", "create", "--pull=never", "--network=none"]
    for k, v in core.load_profile().items():
        create.extend(["--env", f"{k}={v}"])
    cid = core.run(create + [source["Id"]]).stdout.strip()
    if not re.fullmatch(r"[a-f0-9]{64}", cid):
        raise core.DeployError("临时容器 ID 无效。")
    try:
        for name, path in DEST.items():
            core.run(["docker", "cp", str(ROOT / name), f"{cid}:{path}"])
        changes = ["LABEL deployment.bundle.sha256=" + core.recipe_hash(),
                   "LABEL deployment.sm120.prefill=" + lock["files"][RUNTIME]["commit"],
                   'LABEL org.opencontainers.image.title="DeepSeek V4.1 Flash 1214 - GPUStack CN"',
                   'LABEL deployment.validation="Static checks only; GPU acceptance required"']
        cmd = ["docker", "commit"]
        for change in changes:
            cmd.extend(["--change", change])
        candidate = core.run(cmd + [cid]).stdout.strip()
    finally:
        core.run(["docker", "rm", "-v", cid])
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", candidate):
        raise core.DeployError("Docker 未返回候选镜像 ID。")
    new = core.inspect_image(candidate)
    if not new:
        raise core.DeployError("无法读取新镜像。")
    check_image(new, lock, patched=True)
    if core.inspect_image(core.IMAGE):
        raise core.DeployError("目标标签已被其他任务创建，未覆盖。")
    core.run(["docker", "image", "tag", candidate, core.IMAGE])
    core.log(f"离线镜像生成并校验通过 {core.IMAGE}  {candidate}\n仍需加载 1214 模型并完成推理验收。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="原 1017 本地镜像名或 ID，默认自动查找两种旧标签")
    parser.add_argument("--check-only", action="store_true", help="仅检查已有镜像，不制作新镜像")
    args = parser.parse_args()
    try:
        upgrade(args.base, args.check_only)
    except (core.DeployError, OSError, KeyError, ValueError) as exc:
        core.log(f"离线更新未完成，原服务未改动。{exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
