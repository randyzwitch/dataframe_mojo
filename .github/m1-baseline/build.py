"""Build the frozen 58fd baseline. Only the physical M1 runs the resulting worker."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from observe import observe

REV = "58fd81ea0ea8d9810f75a342b730e59f04ac3d77"
TREE = "611628885db1a1c244d617bccdb2ecfc5b1d5ca2"
LOCK = "11bffda6ef74ac80a69aa3c3f96dbd96219a2dfe91aa487d65c81d18da502a49"
FEATURES = "+aes,+altnzcv,+ccdp,+complxnum,+crc,+dotprod,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs"
TARGET = ["--target-triple", "arm64-apple-darwin25.5.0", "--target-cpu", "apple-m1",
          "--target-features", FEATURES, "--target-accelerator", "metal:1"]


def output(*command):
    return subprocess.check_output(command, text=True).strip()


def digest(path):
    reader = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            reader.update(block)
    return reader.hexdigest()


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    workspace = Path(os.environ["GITHUB_WORKSPACE"])
    src = workspace / "product"
    helper = workspace / "helper"
    here = Path(__file__).resolve().parent
    out = workspace / "evidence"
    env = os.environ.copy()
    assert os.uname().machine == "arm64" and os.uname().sysname == "Darwin"
    assert output("git", "-C", src, "rev-parse", "HEAD") == REV
    assert output("git", "-C", src, "rev-parse", "HEAD^{tree}") == TREE
    assert output("git", "-C", helper, "rev-parse", "HEAD") == env["GITHUB_SHA"]
    assert not output("git", "-C", src, "status", "--porcelain")
    assert digest(src / "pixi.lock") == LOCK
    subprocess.run(["shasum", "-a", "256", "-c", "driver.sha256"], cwd=here, check=True)
    shutil.copytree(here, out / "harness", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(helper / ".github/workflows/examples.yml", out / "workflow.yml")
    tracked = subprocess.check_output(["git", "-C", src, "ls-files", "-z"]).decode().strip("\0").split("\0")
    with (out / "product-sources.sha256").open("w") as hashes:
        for filename in sorted(tracked):
            hashes.write(digest(src / filename) + "  " + filename + "\n")
    assert output("pixi", "--version") == "pixi 0.84.2"
    platform = dict(os=output("sw_vers"), kernel=output("uname", "-a"), pixi=output("pixi", "--version"),
                    image=env.get("ImageVersion"), image_os=env.get("ImageOS"),
                    xcode=output("xcodebuild", "-version"), sdk=output("xcrun", "--sdk", "macosx", "--show-sdk-version"),
                    sdk_build=output("xcrun", "--sdk", "macosx", "--show-sdk-build-version"),
                    sdk_path=output("xcrun", "--sdk", "macosx", "--show-sdk-path"),
                    deployment=env["MACOSX_DEPLOYMENT_TARGET"], memory=output("sysctl", "-n", "hw.memsize"),
                    initial_disk=output("df", "-k", workspace), target=TARGET, helper=env["GITHUB_SHA"],
                    product=REV, product_tree=TREE, lock_sha256=LOCK)
    for tool, version in [("clang", "--version"), ("ld", "-v"), ("metal", "--version"), ("metallib", "--version")]:
        location = subprocess.run(["xcrun", "--find", tool], capture_output=True, text=True)
        info = dict(path=location.stdout.strip(), find_exit=location.returncode, find_error=location.stderr.strip())
        if not location.returncode:
            reported = subprocess.run([info["path"], version], capture_output=True, text=True)
            info.update(version=(reported.stdout + reported.stderr).strip(), exit=reported.returncode)
        platform[tool] = info
    json_file(out / "platform.json", platform)
    assert platform["xcode"].splitlines() == ["Xcode 26.6", "Build version 17F113"], platform
    assert (platform["sdk"], platform["sdk_build"], platform["deployment"]) == ("26.5", "25F70", "26.5"), platform
    env["SDKROOT"] = platform["sdk_path"]
    # Same Git settings as the repository's setup-pixi composite action.
    for index, (key, value) in enumerate([("fetch.writeCommitGraph", "false"), ("gc.auto", "0"), ("maintenance.auto", "false")]):
        env[f"GIT_CONFIG_KEY_{index}"] = key
        env[f"GIT_CONFIG_VALUE_{index}"] = value
    env["GIT_CONFIG_COUNT"] = "3"
    observe(["pixi", "install", "--locked", "-e", "gpu", "--manifest-path", src / "pixi.toml"],
            out / "install", workspace, env, 12)
    pixi = ["pixi", "run", "--locked", "-e", "gpu", "--manifest-path", src / "pixi.toml"]
    def in_env(*args):
        return subprocess.check_output([*pixi, *args], cwd=workspace, env=env, text=True).strip()
    compiler = in_env("mojo", "--version")
    assert compiler == "Mojo 1.3.0.dev2026113005 (a86bb859)", compiler
    target = in_env("mojo", "build", *TARGET, "--print-effective-target")
    (out / "effective-target.txt").write_text(target + "\n")
    assert target.splitlines()[0] == "Effective target configuration:"
    assert [w for line in target.splitlines()[1:] for w in line.split()] == TARGET, target
    (out / "compiler.txt").write_text(compiler + "\n")
    dist = out / "dist"
    observe([*pixi, "python3", src / "scripts/build_package.py", "--provider", "metal", "--output", dist],
            out / "package", workspace, env, 12)
    meta = json.loads((dist / "provider.json").read_text())
    assert meta["provider"] == "core-with-mojo-metal" and meta["mojo"] == compiler
    assert meta["core_revision"] == meta["engine_revision"] == REV
    assert not (meta["core_dirty"] or meta["engine_dirty"])
    assert set(meta["packages"]) == {"dataframe.mojoc", "dataframe_metal.mojoc", "dataframe_provider.mojoc"}
    assert all(digest(dist / k) == v for k, v in meta["packages"].items())
    sys.path.insert(0, str(src / "scripts"))
    from build_identity import cpu_build_id
    from metal_build_identity import metal_build_id

    cpu_id = cpu_build_id(src, compiler)
    metal_id = metal_build_id(src, compiler)
    assert (meta["cpu_build_id"], meta["metal_build_id"]) == (cpu_id, metal_id)
    assert meta["runtime_build_id"] == f"dataframe-mojo-metal-v2;cpu={cpu_id};metal={metal_id}"
    driver = here / "src"
    worker = workspace / "worker.pending"
    observe([*pixi, "mojo", "build", "-O3", "-j", "1", *TARGET, "-I", dist, "-I", driver,
             driver / "public_worker.mojo", "-o", worker], out / "compile", workspace, env, 90)
    (out / "otool-L.txt").write_text(output("otool", "-L", worker) + "\n")
    (out / "otool-l.txt").write_text(output("otool", "-l", worker) + "\n")
    load = output("xcrun", "vtool", "-show-build", worker)
    (out / "load-commands.txt").write_text(load + "\n")
    assert output("lipo", "-archs", worker) == "arm64"
    fields = dict(parts for line in load.splitlines() if len(parts := line.split()) == 2)
    assert fields["platform"].upper() == "MACOS" and tuple(map(int, fields["minos"].split("."))) <= (26, 5, 2), fields
    assert not output("git", "-C", src, "status", "--porcelain")
    worker.rename(out / "worker")
    json_file(out / "build-complete.json", dict(worker_sha256=digest(out / "worker"),
              runtime_build_id=meta["runtime_build_id"], product=REV, target=TARGET,
              driver_sha256=digest(driver / "public_worker.mojo"),
              local_m1_validation="pending: load, package identity, observed Metal execution and answer"))
    print("Worker built. Local M1 load and execution pending.", flush=True)


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    main()
