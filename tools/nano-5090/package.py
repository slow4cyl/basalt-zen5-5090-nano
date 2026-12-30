"""Build a Nano source release from Git objects. No checkout, network or publication."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

R3_RELEASE = "f28030cbf5658a9da552e3c6a11888d605406dd1"
R4 = "aa0ba983f59fe6fe0f8f855934a03d5228559f32"
TREE4 = "8898e8803993dde5972c3c1897ede59e44f17bf7"
R4_RELEASE = "32453104275d7f3660663404d1484ce74e970423"
R5 = "4b813b7854021d10264069b00a462543cc4e0af9"
TREE5 = "3e757dfa6c33721515ba56291fe56e0500d1f249"
R5_NATIVE = "d0a61204ee1e85c17a0bf85e3394d01db6153887"
R5_RELEASE = "8a493d54f1e1345b06df9ba516a2af56e94a9955"
R6 = "22a6ff8925d8b8e954d6c3dff24ba1c9d895bad2"
TREE6 = "d9b7e3b6c01a0ad92fce949c97e74174be1fd423"
R6_RELEASE = "24fce2df61f2605dd8dfa214f5516491bdadd5fd"
R9_NATIVE = "c5be6658e4ca60c8338bc390ebd81b58ae6b05a9"
R9 = "b8fded2db0a836b86cde653cc2a679d930519d9f"
TREE9 = "5da8285732af4a365c840f697f86617ae61b9b64"
R9_RELEASE = "883bb65071fe2267acd5cd7934c38be92d5e8b5b"
R10 = "0abf86c9fe2c9a3ea8e4f50581dbc0dc4dc3014a"
TREE10 = "4b8c5a72f3a7fc47f269bdc5f7a5822d3e3e9b8a"
R10_TESTED = "d83aaa63598e014a668fcca34703b5cecd28aeca"
R10_TESTED_TREE = "015218571da72859acb17aadd38d2a758034f41f"
R10_RELEASE = "8b124a52fcf27164672e660a8cce5ee9a37dfb4a"
R11_BASE = "4419ef477a6a0cac5fb440ebbda57500dcad09d5"
R11 = "e62c270bb1632334d83c10c89b7fd0b4b0243fb1"
TREE11 = "3ca7541e4770c012d04be7f6a75b320ffedc0b75"
R11_TESTED = "e95c038854a9653f67b2a09159c59d209c1694db"
R11_TESTED_TREE = "f7276f402974d0519ea890946346fdfb24eea8bf"
R11_RELEASE = "0af4eba13fce5c3b8c3ed8be74cb843fcedbf4ea"
R12 = "bcc9e4ccb13a9d2408130dd94b0da4e8fe561143"
TREE12 = "af181126d1e75f4b10786db7efa405f75e799b8c"
R12_TESTED = "3bc61a76caafc61e1def71fd396fa6a9125477d7"
R12_TESTED_TREE = "a0404a7c4b89675f04b6d42d0eba928476652578"
R12_BOLT = "d839caedb1420627acd2227877aa21c8929069b8ac7dc2b45a74492c2dd94332"
R12_INPUTS = "1cf0187091e3afe8c1e78a37ade2c6af15fe36d3bb7caca59b410498f327a625"
R12_PUBLIC_DELTA = "fe6a397e527c2012eb402923caf22375f487e38c2eefb61a356aed5b6dfe518d"
R12_DELTA = "85b4c2a529f2fbb94798d75faee9fcb7459b0f998450d31f5ab5791c94b64c6b"
R12_FEATURE_MAIN = "289f99ccad42e3bc3ceda3f5424a7638d0bf1c32"
R12_FEATURE_TREE = "4272dae14226c94f47c4481e402453c2004e03fd"
FEATURE_MAIN = "3b0ee56ea3d24c41abbba3989d4bd37bb6e47a98"
FEATURE_MAIN_TREE = "bf5914ad9fcf626c24c4c850e23cb67762d7c9ea"
R12_RELEASE = "5d36809b228e354a991a7d5e20e4c90137f19426"
UPSTREAM_012 = "09a63c28966a905ba28752d74fd99a7ce970c961"
NANO_012 = "07f6aadf07aba0ff48e2aad493a8f364a6fc096d"
NANO_0121_RELEASE = "5ba1a27aaa193922092466f2a4819bc4932e8f48"
NANO_0121_GUIDE = "3c37a16c1a8ad0047359ff1fb00223c3909fb9de"
NANO_0122 = "ed63c28c0d083b21c5e7c00b4f7472515e3faa6e"
NANO_0122_RELEASE = "34e343aecf9cbab11fef2fac5e01de452a3fbf8c"
NANO_0122_GUIDE = "64f736f9a8b24f4ce0291dd77d3f91ae17f7f540"
NANO_0122_MANIFEST = "bf2a5bc852a19bca3c64c6847bc6f9a2f29c22910dcd4901160f11e991ca7b89"
NANO_0123 = "f38a5e5ad7fcb5023c9fe2e0679e50989fbfe35a"
NANO_0123_RELEASE = "ce038092a14e944e71f3de6eed552d5811c9fc26"
NANO_0123_MANIFEST = "119c4c5965d4d5a4579dea81c609146293fc273a8232fe7f2f30ef10883d8007"
NANO_0124 = "242fcd7f07d51d8decb369f2f19f1e903546483d"
TREE_0124 = "6948d9ef874eaaaf5a9b623e0a4acf65b2c51793"
TREE_0123 = "6e91434a4efded55b11e9262553b452798e461a8"
PIN = "tools/nano-5090/revision.json"
GUIDE = "docs/mistral5-nano-5090"
REPO = "https://github.com/slow4cyl/basalt-zen5-5090-nano"
UPSTREAM = "https://github.com/jesdga95/basalt"
BASE = "14a54d72362ff3c92d15acc19fd3054cf20bc3b6"
EARLIER = "21ad71dc9f66421bc39b750d02fb64e816d226e8"
R3 = "104b9ae2584fc3d3db9509ff756c1358cc4d2b1c"
TREE = "f97158c319fac933fd06897cb74c2d4d60bea054"
MAIN = "d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2"
DIAGNOSTIC = "nano-bf16-attention.patch"
CONFIGS = ("nano-64k.json", "nano-1m.json")
VISION = "nano-1m-vision.json"
DEFAULTS = ("upstream-results.json", "upstream-runs.csv", "measurements.json", "benchmarks.json", "context.csv",
            "serve-results.json", "candidate-checks.json", "checks.json", "r4-checks.json",
            "r5-checks.json", "r5-comparison.json", "r5-requests.csv",
            "r6-checks.json", "r6-comparison.json", "r6-requests.csv",
            "r9-checks.json", "r9-comparison.json", "r9-requests.csv", "r9-attributions.json",
            "r10-checks.json", "r10-comparison.json", "r10-requests.csv", "r10-attributions.json",
            "r11-checks.json", "r11-comparison.json", "r11-requests.csv", "r11-attributions.json",
            "r12-checks.json", "r12-comparison.json", "r12-requests.csv", "r12-attributions.json", VISION)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1024**2), b""):
            h.update(buf)
    return h.hexdigest()


GIT_ENV = dict(PATH=os.environ["PATH"], LC_ALL="C", GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1",
               GIT_ALLOW_PROTOCOL="", GIT_ATTR_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")


def git(repo, *args, data=None):
    return subprocess.check_output(["git", "-C", repo, *args], env=GIT_ENV, input=data)


def text(repo, *args):
    return git(repo, *args).decode().strip()


def private_index(repo, rev, tmp):
    commit = text(repo, "rev-parse", "--verify", "--end-of-options", rev + "^{commit}")
    objects = Path(text(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects"))
    require(objects.is_absolute() and "\n" not in str(objects), "invalid object store")
    db = tmp / "index.git"
    git(tmp, "init", "--bare", "--quiet", "--template=", db)
    (db / "objects/info/alternates").write_text(str(objects) + "\n")
    for base in (BASE, EARLIER, R3):
        git(db, "merge-base", "--is-ancestor", base, commit)
    require(text(db, "rev-parse", R3 + "^{tree}") == TREE, "unexpected R3 source tree")
    pin = None
    anchor = R3
    if commit != R3_RELEASE:
        git(db, "merge-base", "--is-ancestor", R3_RELEASE, R4)
        git(db, "merge-base", "--is-ancestor", R4, commit)
        pin = json.loads(git(db, "show", f"{commit}:{PIN}"))
        require(text(db, "rev-parse", R4 + "^{tree}") == TREE4, "unexpected R4 source tree")
        if pin["commit"] in (NANO_0123, NANO_0124):
            anchor = pin["commit"]
            check_nano_revision(db, commit, pin)
        elif pin["commit"] == NANO_0122:
            anchor = NANO_0122
            check_0122(db, commit, pin)
        elif pin["commit"] == NANO_012:
            anchor = NANO_012
            for base in (UPSTREAM_012, R12_RELEASE):
                git(db, "merge-base", "--is-ancestor", base, anchor)
            git(db, "merge-base", "--is-ancestor", anchor, commit)
            require(pin["version"] == "0.12.0.1" and pin["native_commit"] == anchor and
                    pin["upstream_commit"] == UPSTREAM_012 and pin["previous_release"] == R12_RELEASE and
                    text(db, "rev-parse", anchor + "^{tree}") == pin["native_tree"] == pin["tree"],
                    "unexpected Nano 0.12 source tree")
            earlier = json.loads(git(db, "show", f"{R12_RELEASE}:{PIN}"))
            require(pin["contributions"][:len(earlier["contributions"])] == earlier["contributions"] and
                    pin["previous_attributions"] == earlier["attributions"], "missing R12 credits")
        elif pin["commit"] in (R5, R6, R9, R10, R11, R12):
            git(db, "merge-base", "--is-ancestor", R4_RELEASE, R5_NATIVE)
            git(db, "merge-base", "--is-ancestor", R5, commit)
            r5 = pin if pin["commit"] == R5 else json.loads(git(db, "show", f"{R5_RELEASE}:{PIN}"))
            require(r5["commit"] == R5 and text(db, "rev-parse", R5 + "^") == R5_NATIVE
                    and r5["native_commit"] == R5_NATIVE
                    and text(db, "rev-parse", R5_NATIVE + "^{tree}") == r5["native_tree"]
                    and text(db, "rev-parse", R5 + "^{tree}") == r5["tree"] == TREE5,
                    "unexpected R5 source tree")
            anchor = R5
            if pin["commit"] in (R6, R9, R10, R11, R12):
                git(db, "merge-base", "--is-ancestor", R5, R5_RELEASE)
                git(db, "merge-base", "--is-ancestor", R5_RELEASE, R6)
                git(db, "merge-base", "--is-ancestor", R6, commit)
                r6 = pin if pin["commit"] == R6 else json.loads(git(db, "show", f"{R6_RELEASE}:{PIN}"))
                require(r6["commit"] == r6["native_commit"] == R6 and text(db, "rev-parse", R6 + "^{tree}") ==
                        r6["native_tree"] == r6["tree"] == TREE6, "unexpected R6 source tree")
                anchor = R6
                if pin["commit"] in (R9, R10, R11, R12):
                    git(db, "merge-base", "--is-ancestor", R6_RELEASE, R9_NATIVE)
                    git(db, "merge-base", "--is-ancestor", R9, commit)
                    r9 = pin if pin["commit"] == R9 else json.loads(git(db, "show", f"{R9_RELEASE}:{PIN}"))
                    require(r9["commit"] == R9 and text(db, "rev-parse", R9 + "^") == r9["native_commit"] == R9_NATIVE
                            and text(db, "rev-parse", R9_NATIVE + "^{tree}") == r9["native_tree"]
                            and text(db, "rev-parse", R9 + "^{tree}") == r9["tree"] == TREE9,
                            "unexpected R9 source tree")
                    anchor = R9
                    if pin["commit"] in (R10, R11, R12):
                        for left, right in ((R9, R9_RELEASE), (R9_RELEASE, R10), (R10, commit)):
                            git(db, "merge-base", "--is-ancestor", left, right)
                        r10 = pin if pin["commit"] == R10 else json.loads(git(db, "show", f"{R10_RELEASE}:{PIN}"))
                        require(r10["commit"] == R10 and text(db, "rev-parse", R10 + "^{tree}") == r10["tree"] == TREE10
                                and r10["native_commit"] == R10_TESTED and r10["native_tree"] == R10_TESTED_TREE,
                                "unexpected R10 source tree")
                        anchor = R10
                        if pin["commit"] in (R11, R12):
                            for left, right in ((R10, R10_RELEASE), (R10_RELEASE, R11_BASE),
                                                (R11_BASE, R11), (R11, commit)):
                                git(db, "merge-base", "--is-ancestor", left, right)
                            r11 = pin if pin["commit"] == R11 else json.loads(git(db, "show", f"{R11_RELEASE}:{PIN}"))
                            require(r11["commit"] == R11 and text(db, "rev-parse", R11 + "^{tree}") == r11["tree"] == TREE11
                                    and r11["native_commit"] == R11_TESTED and r11["native_tree"] == R11_TESTED_TREE,
                                    "unexpected R11 source tree")
                            anchor = R11
                            if pin["commit"] == R12:
                                for left, right in ((R11, R11_RELEASE), (R11_RELEASE, R12), (R12, commit)):
                                    git(db, "merge-base", "--is-ancestor", left, right)
                                require(text(db, "rev-parse", R12 + "^{tree}") == pin["tree"] == TREE12
                                        and pin["native_commit"] == R12_TESTED
                                        and pin["native_tree"] == R12_TESTED_TREE
                                        and pin["inputs_sha256"] == R12_INPUTS, "unexpected R12 source tree")
                                anchor = R12
        else:
            require(pin["commit"] == R4 and pin["tree"] == TREE4, "unexpected R4 revision")
            anchor = R4
    changed = git(db, "diff", "--no-renames", "--name-only", "-z", anchor, commit).decode().split("\0")
    for name in filter(None, changed):
        require(name.startswith(("docs/", "assets/", "tools/nano-5090/", ".github/")) or
                name in {"build-nano", "README.md", ".gitignore", ".gitattributes", ".dockerignore",
                         "tools/check_file_lines.py", "cmake/git_stamp.cmake"}, f"review changes outside release material: {name}")
    return db, commit, pin


def listing(db, commit):
    files = {}
    for rec in git(db, "ls-tree", "-rz", commit).split(b"\0"):
        if not rec:
            continue
        info, name = rec.decode().split("\t", 1)
        mode, kind, oid = info.split()
        require(mode in ("100644", "100755") and kind == "blob", f"unexpected Git entry {name}")
        require("\\" not in name and all(ord(c) >= 32 for c in name) and
                not name.startswith(("/", "bin/", "build/", ".venv/", "models/")) and
                ".." not in name.split("/") and not name.endswith((".basalt", ".gcda", ".fdata", ".o", ".pyc")),
                f"unintended file {name}")
        files[name] = (int(mode, 8) & 0o777, oid)
    for name in ("LICENSE", "THIRD_PARTY_LICENSES", "build-nano", ".github/workflows/release.yml",
                 "tools/nano-5090/build.py", "tools/nano-5090/profile.cmake", "tools/nano-5090/profile_build.py",
                 "tools/nano-5090/train.py", f"{GUIDE}/build.md", f"{GUIDE}/profiles.md",
                 f"{GUIDE}/upstream-results.json", f"{GUIDE}/{DIAGNOSTIC}"):
        require(name in files, f"missing committed file {name}")
    require(files["build-nano"][0] == 0o755, "build-nano must be executable in Git")
    workflow = git(db, "show", commit + ":.github/workflows/release.yml")
    require(re.search(rb'^  CUDA_VERSION: "13\.0\.', workflow, re.M), "check the CUDA minimum in release.yml")
    return files


def archive(db, commit, files, path, stem, pin):
    inputs = {}
    linked = set()
    command = ["git", "-C", db, "-c", "tar.umask=0022", "archive", "--format=tar", "--prefix=" + stem + "/", commit]
    with path.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", compresslevel=6, mtime=0) as z:
        with subprocess.Popen(command, env=GIT_ENV, stdout=subprocess.PIPE) as proc:
            shutil.copyfileobj(proc.stdout, z, length=1024**2)
            require(proc.wait() == 0, "git archive failed")
    remaining = files.copy()
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            require((member.name == stem or member.name.startswith(stem + "/")) and
                    ".." not in member.name.split("/"), "unexpected archive path")
            if member.isdir():
                continue
            name = member.name[len(stem) + 1:]
            require(member.isfile() and name in remaining, f"unexpected archive member {name}")
            mode, oid = remaining.pop(name)
            require(member.mode & 0o777 == mode, f"archive mode changed for {name}")
            h = hashlib.sha1(f"blob {member.size}\0".encode(), usedforsecurity=False)
            digest = hashlib.sha256()
            page = pin and pin["commit"] in (NANO_0122, NANO_0123, NANO_0124) and (
                name in ("README.md", GUIDE + ".md") or name.startswith(GUIDE + "/") and name.endswith(".md"))
            with tar.extractfile(member) as source:
                for block in iter(lambda: source.read(-1 if page else 1024**2), b""):
                    h.update(block)
                    digest.update(block)
                    if page:
                        for target in re.findall(rb"\]\(([^)\s#]+)", block):
                            dest = posixpath.normpath(posixpath.join(posixpath.dirname(name), target.decode()))
                            if dest in files:
                                linked.add(dest)
            require(h.hexdigest() == oid, f"archive content changed for {name}")
            if name in ("CMakeLists.txt", "CMakePresets.json") or name.startswith(
                    ("cmake/", "src/", "include/", "data/", "serve/")):
                inputs[name] = digest.hexdigest()
        require(tar.pax_headers.get("comment") == commit and not remaining, "incomplete source archive")
    if pin:
        data = "".join(f"{inputs[name]}  {name}\n" for name in sorted(inputs))
        require(hashlib.sha256(data.encode()).hexdigest() == pin["inputs_sha256"], "archive engine inputs changed")
    return linked


def apply(db, base, patch):
    git(db, "read-tree", base)
    git(db, "apply", "--cached", "--whitespace=error", "-", data=patch)
    return text(db, "write-tree")


def update_patches(db, directory, result, number, base, full, revision, *, code_base=None):
    credits = [f"{', '.join([row['author'], *row.get('coauthors', [])])} — {row['scope']}\n  {row['pull']} at {row['source_commit']}"
               for row in revision["contributions"]]
    if number in (9, 10):
        credits += ["", "Integration and benchmarks by slow4cyl with OpenAI Codex.",
                    "Pinnacle artwork generated with OpenAI image generation via Codex.",
                    f"Credits and notices {REPO}/blob/{full}/{GUIDE}/credits.md",
                    f"Source ledger {REPO}/blob/{full}/{GUIDE}/r{number}-attributions.json"]
    if number in (11, 12):
        credits += ["", "Integration and benchmarks by slow4cyl with OpenAI Codex.",
                    f"Credits and notices {REPO}/blob/{full}/{GUIDE}/credits.md",
                    f"Source ledger {REPO}/blob/{full}/{GUIDE}/r{number}-attributions.json"]
    parts = ((f"nano-r{number}.patch", code_base or base, revision["commit"]),
             (f"nano-r{number}-source.patch", base, full))
    for name, base, target in parts:
        patch = git(db, "diff", "--full-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                    base, target)
        tree = text(db, "rev-parse", target + "^{tree}")
        header = [f"Basalt Nano on Zen 5 and RTX 5090 · {name}", f"Base {REPO}/commit/{base}",
                  f"Target {REPO}/commit/{target}", f"Target tree {tree}", "", *credits, "", ""]
        patch = "\n".join(header).encode() + patch
        require(apply(db, base, patch) == tree, f"incorrect tree for {name}")
        require(not re.search(rb"^\+.*(?:/(?:home|Users)/[^/\s]+/|-----BEGIN [A-Z ]*PRIVATE KEY-----)", patch, re.M),
                f"review machine-specific additions in {name}")
        (directory / name).write_bytes(patch)
        result[name] = dict(base_commit=base, result_commit=target, result_tree=tree)


def patches(db, commit, directory, pin):
    result = {}
    for name, base in (("nano-engine.patch", BASE), ("nano-r3.patch", EARLIER)):
        patch = git(db, "diff", "--full-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                    base, R3)
        require(apply(db, base, patch) == TREE, f"{name} did not recreate the R3 tree")
        path = directory / name
        path.write_bytes(patch)
        if base == EARLIER:
            require(sha(path) == "25ed0808192f9ccb97eeed3e94d83184640fe7faf22e4ff832f6bc5afedae783",
                    "release build patch differs from the R3 record")
        result[name] = dict(base_commit=base, result_tree=TREE)
    if pin:
        for info in result.values():
            info["result_commit"] = R3
        if pin["commit"] in (R5, R6, R9, R10, R11, R12):
            r4 = json.loads(git(db, "show", f"{R4_RELEASE}:{PIN}"))
            update_patches(db, directory, result, 4, R3_RELEASE, R4_RELEASE, r4)
            if pin["commit"] in (R6, R9, R10, R11, R12):
                r5 = json.loads(git(db, "show", f"{R5_RELEASE}:{PIN}"))
                update_patches(db, directory, result, 5, R4_RELEASE, R5_RELEASE, r5)
                if pin["commit"] in (R9, R10, R11, R12):
                    r6 = json.loads(git(db, "show", f"{R6_RELEASE}:{PIN}"))
                    update_patches(db, directory, result, 6, R5_RELEASE, R6_RELEASE, r6)
                    if pin["commit"] in (R10, R11, R12):
                        r9 = json.loads(git(db, "show", f"{R9_RELEASE}:{PIN}"))
                        update_patches(db, directory, result, 9, R6_RELEASE, R9_RELEASE, r9)
                        previous = commit if pin["commit"] == R10 else R10_RELEASE
                        r10 = pin if pin["commit"] == R10 else json.loads(git(db, "show", f"{R10_RELEASE}:{PIN}"))
                        update_patches(db, directory, result, 10, R9_RELEASE, previous, r10)
                        patch = (directory / "nano-r10.patch").read_bytes()
                        require(apply(db, R9_NATIVE, patch) == R10_TESTED_TREE, "R10 measurement tree mismatch")
                        result["nano-r10.patch"].update(measurement_base=R9_NATIVE, measurement_tree=R10_TESTED_TREE)
                        if pin["commit"] in (R11, R12):
                            full = commit if pin["commit"] == R11 else R11_RELEASE
                            r11 = pin if pin["commit"] == R11 else json.loads(git(db, "show", f"{R11_RELEASE}:{PIN}"))
                            update_patches(db, directory, result, 11, R10_RELEASE, full, r11, code_base=R11_BASE)
                            check_r11_patch(db, directory, result)
                            if pin["commit"] == R12:
                                update_patches(db, directory, result, 12, R11_RELEASE, commit, pin)
                                check_r12_patch(db, directory, result)
                    else:
                        update_patches(db, directory, result, 9, R6_RELEASE, commit, pin)
                else:
                    update_patches(db, directory, result, 6, R5_RELEASE, commit, pin)
            else:
                update_patches(db, directory, result, 5, R4_RELEASE, commit, pin)
        else:
            update_patches(db, directory, result, 4, R3_RELEASE, commit, pin)
    bf16 = git(db, "show", f"{commit}:{GUIDE}/{DIAGNOSTIC}")
    require(apply(db, R3, bf16) == "a8fa2ecb886e2b1d19c768ef640e6614b68928b7", "unexpected BF16 patch")
    diagnostic_tree = apply(db, commit, bf16)
    (directory / DIAGNOSTIC).write_bytes(bf16)
    result[DIAGNOSTIC] = dict(base_commit=commit, result_tree=diagnostic_tree, optional=True, measured=False)
    return result


def check_r11_patch(db, directory, result):
    # Reconstruct the two measurement trees in order, including in a public-only clone.
    patch = (directory / "nano-r11.patch").read_bytes()
    require(apply(db, R10_TESTED_TREE, patch) == R11_TESTED_TREE, "R11 measurement tree mismatch")
    # The R10 tag predates two documentation commits. Verify exactly what changes on that base as well.
    tag_tree = apply(db, R10_RELEASE, patch)
    newer = git(db, "diff", "--name-only", "-z", "--no-renames", R10_RELEASE, R11_BASE).split(b"\0")
    require(all(name == b"README.md" or name.startswith(b"docs/") for name in newer if name),
            "unexpected engine changes after the R10 tag")
    docs_patch = git(db, "diff", "--full-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                     R10_RELEASE, R11_BASE)
    require(apply(db, tag_tree, docs_patch) == TREE11, "unexpected differences on the R10 tag")
    result["nano-r11.patch"].update(measurement_base=R10_TESTED, measurement_base_tree=R10_TESTED_TREE,
                                  measurement_tree=R11_TESTED_TREE, tag_base=R10_RELEASE, tag_tree=tag_tree)


OPENAPI = "serve/api/openapi.py"
OPENAPI_TEST = "serve/tests/test_openapi.py"
NATIVE_API = ("3645ed5593222660138616fb28c147d28d626a09", "ddb83c18bc328ad90f849233c0ba141c72b21764")


def measured_delta(public, delta):
    # Public R11 already documented timings_per_token. Only this index line can differ.
    old, new = [text(public, "rev-parse", ref + ":" + OPENAPI) for ref in (R11_RELEASE, R12)]
    marker = f"diff --git a/{OPENAPI} b/{OPENAPI}\nindex "
    before = f"{marker}{old}..{new} 100644\n".encode()
    after = f"{marker}{NATIVE_API[0]}..{NATIVE_API[1]} 100644\n".encode()
    require(delta.count(before) == 1 and before != after, "unexpected R12 OpenAPI patch header")
    require(hashlib.sha256(delta).hexdigest() == R12_PUBLIC_DELTA, "R12 public delta changed")
    measured = delta.replace(before, after, 1)
    require(hashlib.sha256(measured).hexdigest() == R12_DELTA, "R12 measured delta changed")
    return measured


def r12_inputs(db, ref):
    listing = git(db, "ls-tree", "-rz", ref, "--", "CMakeLists.txt", "CMakePresets.json",
                  "cmake/", "src/", "include/", "data/", "serve/")
    entries = {}
    for record in listing.split(b"\0"):
        if record:
            info, name = record.split(b"\t", 1)
            entries[name.decode()] = info
    return entries


def verify_r12_delta(public, measured):
    flags = ("diff", "--full-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames")
    delta = git(public, *flags, R11_RELEASE, R12)
    require(measured_delta(public, delta) == git(measured, *flags, R11_TESTED_TREE, R12_TESTED_TREE),
            "public and measured changes differ beyond the OpenAPI blob IDs")
    prior = None
    for before, native in ((R11_RELEASE, R11_TESTED_TREE), (R12, R12_TESTED_TREE)):
        a, b = r12_inputs(public, before), r12_inputs(measured, native)
        different = {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)}
        require(different == {OPENAPI, OPENAPI_TEST}, "unexpected difference in the measured inputs")
        lines = git(public, "show", before + ":" + OPENAPI).splitlines(keepends=True)
        other = git(measured, "show", native + ":" + OPENAPI).splitlines(keepends=True)
        starts = [i for i, line in enumerate(lines) if line.lstrip().startswith(b'"timings_per_token":')]
        require(len(starts) == 1, "review the OpenAPI timing property")
        i = starts[0]
        require(lines[:i] + lines[i+3:] == other, "unexpected OpenAPI schema changes")
        # The public-only schema description and its test must survive this update verbatim.
        gap = (lines[i:i+3], a[OPENAPI_TEST], b[OPENAPI_TEST])
        require(prior is None or prior == gap, "unexpected change to earlier OpenAPI documentation or its test")
        prior = gap


def check_r12_patch(db, directory, result):
    # check_r11_patch created the measured parent in the disposable store of this public-only clone.
    patch = (directory / "nano-r12.patch").read_bytes()
    delta = git(db, "diff", "--full-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                R11_RELEASE, R12)
    require(patch.endswith(delta), "unexpected engine patch")
    require(apply(db, R11_TESTED_TREE, measured_delta(db, delta)) == R12_TESTED_TREE,
            "R12 measured tree mismatch")
    verify_r12_delta(db, db)
    result["nano-r12.patch"].update(measurement_base=R11_TESTED, measurement_base_tree=R11_TESTED_TREE,
                                   measurement_tree=R12_TESTED_TREE, code_diff_sha256=R12_PUBLIC_DELTA,
                                   measurement_diff_sha256=R12_DELTA, measurement_index_path=OPENAPI,
                                   measurement_index_blobs=list(NATIVE_API))


def assets(db, commit, files, directory, extras):
    names = {key: None for key in (*CONFIGS, *DEFAULTS) if f"{GUIDE}/{key}" in files}
    for item in extras:
        name, sep, file = item.partition("=")
        require(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(?:csv|json)", name)
                and name != "source.json", "pass --asset NAME.json or --asset NAME.csv[=FILE]")
        require(name not in names or names[name] is None, f"duplicate external asset {name}")
        names[name] = Path(file) if sep else None
    for name, source in names.items():
        blob = f"{GUIDE}/{name}"
        stored = git(db, "show", f"{commit}:{blob}") if blob in files else None
        if source is None:
            require(stored, f"missing asset {blob}")
            data = stored
        else:
            require(source.is_file() and not source.is_symlink(), f"expected a regular file for {name}")
            data = source.read_bytes()
            require(data and (stored is None or stored == data), f"external asset differs from committed {name}")
        require(not re.search(rb"/(?:home|Users)/[^/\s]+/|-----BEGIN [A-Z ]*PRIVATE KEY-----", data),
                f"review machine-specific content in {name}")
        if name.endswith(".json"):
            parsed = json.loads(data)
            if name in (*CONFIGS, VISION):
                require(parsed["server"]["host"] == "127.0.0.1" and len(parsed["models"]) == 1 and
                        parsed["models"][0]["model"] == "./model.basalt", f"unsafe config template {name}")
        (directory / name).write_bytes(data)
    require(set(CONFIGS) <= set(names), "missing one or both model templates")


def r9_assets(db, commit, files, dist, pin):
    for name in ("r9.md", "credits.md", "credits-r6.md", "r9-attributions.json", "r9-checks.json",
                 "r9-comparison.json", "r9-requests.csv", "images/r9-desktop.jpg", "images/r9-mobile.jpg"):
        require(f"{GUIDE}/{name}" in files, f"missing R9 material {name}")
    for name in CONFIGS:
        model = json.loads((dist / name).read_bytes())["models"][0]
        require(model["fit-max-tokens"] is True and model["vision"] == "off"
                and model["max-context"] == (65536 if name == "nano-64k.json" else 1048576),
                f"unexpected profile defaults in {name}")
    checks = json.loads((dist / "r9-checks.json").read_bytes())
    comparison = json.loads((dist / "r9-comparison.json").read_bytes())
    for item in (checks, comparison):
        require((item["baseline"], item["native"], item["server"]) == (R6, R9_NATIVE, R9),
                "unexpected R9 measurement revisions")
    credits = dist / "R9-CREDITS.md"
    credits.write_bytes(git(db, "show", f"{commit}:{GUIDE}/credits.md"))
    ledger = dist / "r9-attributions.json"
    require(sha(credits) == pin["attributions"]["credits_sha256"]
            and sha(ledger) == pin["attributions"]["ledger_sha256"], "credits changed since revision pin")
    records = json.loads(ledger.read_bytes())
    require(records["scope"]["source"] == R9 and records["scope"]["native_source"] == R9_NATIVE
            and records["scope"]["previous_release"]["commit"] == R6_RELEASE, "unexpected attribution scope")
    require({row["integrated"] for row in pin["contributions"]} ==
            set(text(db, "rev-list", f"{R6_RELEASE}..{R9}").splitlines()), "incomplete R9 commit credits")
    ports = {row["pull"]: row for row in pin["contributions"]}
    for entry in records["ports_since_r6"]:
        contribution = ports[entry["pr"]]
        require(contribution["source_commit"] in entry["applied_sources"]
                and entry["integrated"] == contribution["integrated"]
                and entry["author"] in contribution["author"], f"inconsistent credit for {entry['pr']}")
    for entry in records["license_and_source_files"]:
        data = git(db, "show", f"{commit}:{entry['path']}")
        require(hashlib.sha256(data).hexdigest() == entry["sha256"], f"review notices in {entry['path']}")


def r10_assets(db, commit, files, dist, pin):
    for name in ("r10.md", "r10-results.md", "r10_data.py", "r10-charts.py", "credits.md", VISION,
                 "r10-attributions.json", "r10-checks.json", "r10-comparison.json", "r10-requests.csv",
                 "images/r10-vision-web.png", "images/r10-vision-phone.png",
                 "images/r10-service-web.png", "images/r10-service-phone.png"):
        require(f"{GUIDE}/{name}" in files, f"missing R10 material {name}")
    for name in CONFIGS:
        require((dist / name).read_bytes() == git(db, "show", f"{R9_RELEASE}:{GUIDE}/{name}"),
                f"unexpected change to {name}")
    settings = json.loads((dist / "nano-1m.json").read_bytes())
    settings["models"][0].update({"vision": "dynamic", "vision-stream": True})
    require(json.loads((dist / VISION).read_bytes()) == settings, "vision preset mismatch")
    for name in ("r10-checks.json", "r10-comparison.json"):
        report = json.loads((dist / name).read_bytes())
        require((report["baseline"], report["native"], report["server"]) == (R9_NATIVE, R10_TESTED, R10),
                f"check recorded revisions for {name}")
    require(report["requests_sha256"] == sha(dist / "r10-requests.csv"), "R10 request digest mismatch")
    raw = git(db, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-renames",
              R9_RELEASE, R10)
    require(report["source"]["measured_tree"] == R10_TESTED_TREE
            and hashlib.sha256(raw).hexdigest() == report["source"]["code_diff_sha256"], "R10 engine delta changed")
    for image in report["charts"]:
        data = git(db, "show", f"{commit}:{GUIDE}/{image['image']}")
        require(hashlib.sha256(data).hexdigest() == image["sha256"], "changed R10 test image")
    credits = dist / "R10-CREDITS.md"
    credits.write_bytes(git(db, "show", f"{commit}:{GUIDE}/credits.md"))
    ledger = dist / "r10-attributions.json"
    require(sha(credits) == pin["attributions"]["credits_sha256"]
            and sha(ledger) == pin["attributions"]["ledger_sha256"], "credits changed since revision pin")
    records = json.loads(ledger.read_bytes())
    require(records["scope"]["source"] == R10 and records["scope"]["native_source"] == R10_TESTED
            and records["scope"]["previous_release"]["commit"] == R9_RELEASE, "unexpected R10 attribution scope")
    ports = {row["pull"]: row for row in pin["contributions"]}
    require(set(text(db, "rev-list", f"{R9_RELEASE}..{R10}").splitlines()) ==
            {row["integrated"] for row in ports.values()}, "incomplete R10 commit credits")
    for entry in records["ports_since_r9"]:
        port = ports[entry["pr"]]
        require(port["source_commit"] in entry["applied_sources"] and port["integrated"] == entry["integrated"]
                and port["author"] == entry["author"], "R10 contribution mismatch")
    for entry in records["license_and_source_files"]:
        data = git(db, "show", f"{commit}:{entry['path']}")
        require(hashlib.sha256(data).hexdigest() == entry["sha256"], f"review notices in {entry['path']}")


def r11_assets(db, commit, files, dist, pin):
    for name in ("r11.md", "r11-results.md", "r11_data.py", "r11_slices.py", "credits.md", VISION,
                 "r11-attributions.json", "r11-checks.json", "r11-comparison.json", "r11-requests.csv"):
        require(f"{GUIDE}/{name}" in files, f"missing R11 material {name}")
    for name in (*CONFIGS, VISION):
        require((dist / name).read_bytes() == git(db, "show", f"{R10_RELEASE}:{GUIDE}/{name}"),
                f"unexpected change to {name}")
    for name in ("r11-checks.json", "r11-comparison.json"):
        report = json.loads((dist / name).read_bytes())
        require((report["baseline"], report["native"], report["server"]) == (R10_TESTED, R11_TESTED, R11),
                f"check recorded revisions for {name}")
    require(report["requests_sha256"] == sha(dist / "r11-requests.csv"), "R11 request digest mismatch")
    checks = json.loads((dist / "r11-checks.json").read_bytes())
    measurement = checks["CPU_parity"]["measurement"]
    test_dir = "tools/nano-5090"
    for name in ("sectors.cpp", "sectors.md", "gpu-method.md", "gate-pair.cpp", "gate-tail.patch"):
        require(f"{test_dir}/{name}" in files, f"missing R11 check file {name}")
    fixture = f"{test_dir}/sectors.cpp"
    require(measurement["public_fixture"] == fixture and measurement["fixture_sha256"] ==
            hashlib.sha256(git(db, "show", f"{commit}:{fixture}")).hexdigest(),
            "standalone CPU fixture differs from the measured source")
    for version, code in (("r10", R10_RELEASE), ("r11", R11)):
        header = git(db, "show", f"{code}:src/kernels/cpu/sectors/down.hpp")
        require(measurement["down_sha256"][version] == hashlib.sha256(header).hexdigest(),
                f"wrong measured CPU source for {version}")
    raw = git(db, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-renames",
              R11_BASE, R11)
    digest = hashlib.sha256(raw).hexdigest()
    provenance = pin["native_provenance"]
    require(report["source"]["measured_tree"] == provenance["measured_tree"] == R11_TESTED_TREE
            and report["source"]["public_code_tree"] == TREE11
            and digest == report["source"]["code_diff_sha256"]
            and provenance["measured_revision"] == R11_TESTED and provenance["native_base"] == R10_TESTED
            and provenance["public_code_commit"] == R11, "R11 engine delta changed")
    native_raw = git(db, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-renames",
                     R10_TESTED_TREE, R11_TESTED_TREE)
    require(hashlib.sha256(native_raw).hexdigest() == provenance["native_delta_sha256"], "R11 native delta changed")
    for image in report.get("charts", []):
        data = git(db, "show", f"{commit}:{GUIDE}/{image['image']}")
        require(hashlib.sha256(data).hexdigest() == image["sha256"], "changed R11 test image")
    credits = dist / "R11-CREDITS.md"
    credits.write_bytes(git(db, "show", f"{commit}:{GUIDE}/credits.md"))
    ledger = dist / "r11-attributions.json"
    require(sha(credits) == pin["attributions"]["credits_sha256"]
            and sha(ledger) == pin["attributions"]["ledger_sha256"], "credits changed since revision pin")
    records = json.loads(ledger.read_bytes())
    scope = records["scope"]
    require((scope["source"], scope["tree"], scope["native_source"], scope["native_tree"]) ==
            (R11, TREE11, R11_TESTED, R11_TESTED_TREE)
            and scope["previous_release"]["commit"] == R10_RELEASE, "unexpected R11 attribution scope")
    require(set(text(db, "rev-list", f"{R11_BASE}..{R11}").splitlines()) ==
            {row["integrated"] for row in pin["contributions"]}, "incomplete R11 commit credits")
    followup = records["r11_local_followup"]
    local = records["r11_local_source"]
    path = "src/kernels/cpu/sectors/down.hpp"
    require(followup in pin["contributions"] and followup["author"] == "slow4cyl"
            and followup["source_commit"] == followup["integrated"] == R11
            and followup["pull"] == f"{REPO}/commit/{R11}", "invalid R11 local author or source")
    require(local["path"] == path and text(db, "diff", "--name-only", "--no-renames", R11 + "^", R11) == path
            and local["original_blob"] == text(db, "rev-parse", R11 + "^:" + path)
            and local["result_blob"] == text(db, "rev-parse", R11 + ":" + path), "invalid R11 CPU change")
    local_raw = git(db, "diff", "--full-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                    R11 + "^", R11)
    require(hashlib.sha256(local_raw).hexdigest() == local["patch_sha256"], "R11 local patch mismatch")
    ports = records["ports_since_r10"]
    require({row["pull"] for row in pin["contributions"] if row["pull"].startswith(UPSTREAM + "/pull/")} ==
            {entry["pr"] for entry in ports if entry["pr"].startswith(UPSTREAM + "/pull/")},
            "missing source or attribution for R11 port")
    for entry in ports:
        require(any(row["pull"] == entry["pr"] and row["source_commit"] in entry["applied_sources"]
                    and row["integrated"] == entry["integrated"] and row["author"] == entry["author"]
                    for row in pin["contributions"]), "R11 contribution mismatch")
    for entry in records["license_and_source_files"]:
        data = git(db, "show", f"{commit}:{entry['path']}")
        require(hashlib.sha256(data).hexdigest() == entry["sha256"], f"review notices in {entry['path']}")


def validate_r12_credits(db, pin, records):
    rows = pin["contributions"]
    commits = set(text(db, "rev-list", f"{R11_RELEASE}..{R12}").splitlines())
    require(commits and commits == {row["integrated"] for row in rows}, "incomplete R12 engine credits")
    for row in rows:
        require(re.fullmatch(r"[0-9a-f]{40}", row["source_commit"])
                and row["pull"].startswith("https://") and row["author"].strip() and row["scope"].strip(),
                "incomplete R12 contribution")
    if "contributions" in records:
        require(rows == records["contributions"], "R12 contributions do not match the source ledger")
    scope = records["scope"]
    require((scope["source"], scope["tree"], scope["native_source"], scope["native_tree"]) ==
            (R12, TREE12, R12_TESTED, R12_TESTED_TREE)
            and scope["previous_release"]["commit"] == R11_RELEASE, "unexpected R12 attribution scope")
    if "ports_since_r11" in records:
        for port in records["ports_since_r11"]:
            require(any(r["pull"] == port["pr"] and r["source_commit"] in port["applied_sources"]
                        and r["integrated"] == port["integrated"] and r["author"] == port["author"]
                        for r in rows), f"review attribution for {port['pr']}")


def r12_assets(db, commit, files, dist, pin):
    for name in ("r12.md", "r12-results.md", "credits.md", "r12-attributions.json", "r12-checks.json",
                 "r12-comparison.json", "r12-requests.csv"):
        require(f"{GUIDE}/{name}" in files, f"missing R12 material {name}")
    for name in (*CONFIGS, VISION):
        require((dist / name).read_bytes() == git(db, "show", f"{R11_RELEASE}:{GUIDE}/{name}"),
                f"unexpected change to {name}")
    for name in ("r12-checks.json", "r12-comparison.json"):
        report = json.loads((dist / name).read_bytes())
        require((report["baseline"], report["native"], report["server"]) == (R11_TESTED, R12_TESTED, R12),
                f"check recorded revisions for {name}")
    require(report["requests_sha256"] == sha(dist / "r12-requests.csv"), "R12 request digest mismatch")
    require(R12_FEATURE_MAIN.encode() in git(db, "show", f"{commit}:{GUIDE}/vs-main.md"),
            "R12 source comparison revision changed")
    provenance = pin["native_provenance"]
    require(provenance["measured_revision"] == R12_TESTED and provenance["measured_tree"] == R12_TESTED_TREE
            and provenance["native_base"] == R11_TESTED and provenance["native_delta_sha256"] == R12_DELTA
            and provenance["public_code_commit"] == R12 and provenance["public_delta_sha256"] == R12_PUBLIC_DELTA
            and provenance["measured_engine_sha256"] == R12_BOLT,
            "unexpected R12 native build")
    credits = dist / "R12-CREDITS.md"
    credits.write_bytes(git(db, "show", f"{commit}:{GUIDE}/credits.md"))
    ledger = dist / "r12-attributions.json"
    attr = pin["attributions"]
    require(attr["upgrade_from"] == R11_RELEASE and attr["credits"] == f"{GUIDE}/credits.md"
            and attr["ledger"] == f"{GUIDE}/r12-attributions.json"
            and sha(credits) == attr["credits_sha256"] and sha(ledger) == attr["ledger_sha256"],
            "credits changed since revision pin")
    records = json.loads(ledger.read_bytes())
    validate_r12_credits(db, pin, records)
    for item in records.get("license_and_source_files", []):
        raw = git(db, "show", f"{commit}:{item['path']}")
        require(hashlib.sha256(raw).hexdigest() == item["sha256"], f"review notices in {item['path']}")


def check_0122(db, commit, pin):
    chain = (UPSTREAM_012, NANO_012, NANO_0121_RELEASE, NANO_0121_GUIDE, NANO_0122, commit)
    for a, b in zip(chain, chain[1:]):
        git(db, "merge-base", "--is-ancestor", a, b)
    require(pin["version"] == "0.12.0.2" and pin["basalt_version"] == "0.12.0" and
            pin["previous_release"] == NANO_0121_RELEASE and pin["upstream_commit"] == UPSTREAM_012 and
            pin["commit"] == pin["native_commit"] == NANO_0122 and
            pin["tree"] == pin["native_tree"] == text(db, "rev-parse", NANO_0122 + "^{tree}"),
            "unexpected Nano engine revision")
    require(r12_inputs(db, NANO_0122) == r12_inputs(db, commit), "engine inputs changed after verification")
    raw = git(db, "show", f"{NANO_0121_RELEASE}:{PIN}")
    old = json.loads(raw)
    previous = pin["previous_manifest"]
    require(previous["commit"] == NANO_0121_RELEASE and previous["path"] == PIN and
            previous["sha256"] == hashlib.sha256(raw).hexdigest() and
            pin["previous_attributions"] == old["previous_attributions"], "missing attribution history")
    attr = pin["attributions"]
    for key in ("credits", "ledger"):
        data = git(db, "show", f"{commit}:{attr[key]}")
        require(hashlib.sha256(data).hexdigest() == attr[key + "_sha256"], f"{key} differs from source pin")
    contributions = json.loads(git(db, "show", f"{commit}:{attr['ledger']}"))["contributions"]
    prior = old["contributions"]
    require(pin["contributions"][:len(prior)] == prior and
            pin["contributions"] in (contributions, prior + contributions), "contribution history changed")
    git(db, "show", f"{commit}:{GUIDE}/{pin['version']}.md")


def check_nano_revision(db, commit, pin):
    engine = pin["commit"]
    if engine == NANO_0124:
        version, tree, previous = "0.12.0.4", TREE_0124, NANO_0123
        prior, parent, manifest = NANO_0123_RELEASE, NANO_0123_RELEASE, NANO_0123_MANIFEST
    else:
        require(engine == NANO_0123, "unexpected Nano revision")
        version, tree, previous = "0.12.0.3", TREE_0123, NANO_0122
        prior, parent, manifest = NANO_0122_RELEASE, NANO_0122_GUIDE, NANO_0122_MANIFEST
    raw = git(db, "show", f"{prior}:{PIN}")
    old = json.loads(raw)
    require(hashlib.sha256(raw).hexdigest() == manifest and old["commit"] == previous,
            "unexpected previous Nano source pin")
    chain = (UPSTREAM_012, previous, prior, parent, engine, commit)
    for a, b in zip(chain, chain[1:]):
        git(db, "merge-base", "--is-ancestor", a, b)
    require(pin["version"] == version and pin["basalt_version"] == "0.12.0" and
            pin["previous_release"] == prior and pin["upstream_commit"] == UPSTREAM_012 and
            pin["commit"] == pin["native_commit"] == engine and
            pin["tree"] == pin["native_tree"] == tree == text(db, "rev-parse", engine + "^{tree}"),
            "unexpected Nano engine revision")
    require(r12_inputs(db, engine) == r12_inputs(db, commit), "engine inputs changed after verification")
    require(pin["previous_manifest"] == dict(commit=prior, path=PIN, sha256=manifest) and
            pin["previous_attributions"] == old["previous_attributions"] and
            pin["prior_release_attributions"] == old["attributions"], "missing attribution history")
    attr = pin["attributions"]
    require(attr["credits"] == f"{GUIDE}/credits.md" and attr["ledger"] == f"{GUIDE}/{version}-attributions.json"
            and attr["baseline"] == UPSTREAM_012 and attr["upgrade_from"] == prior
            and attr["documentation_base"] == parent, "wrong attribution base")
    for key in ("credits", "ledger"):
        raw = git(db, "show", f"{commit}:{attr[key]}")
        require(hashlib.sha256(raw).hexdigest() == attr[key + "_sha256"], f"{key} differs from source pin")
    rows = json.loads(git(db, "show", f"{commit}:{attr['ledger']}"))
    earlier = old["previous_attributions"]
    historic = git(db, "show", f"{prior}:{earlier['ledger']}")
    require(hashlib.sha256(historic).hexdigest() == earlier["ledger_sha256"], "earlier credit digest mismatch")
    history = json.loads(historic)["previous_manifest_contributions"] + old["contributions"]
    scope = rows["scope"]
    require(rows["edition"] == "Basalt Nano " + version and scope["source"] == engine and
            scope["tree"] == pin["tree"] and scope["upstream"] == UPSTREAM_012 and
            scope["previous_release"]["commit"] == prior, "attribution scope changed")
    require(rows["previous_manifest_contributions"] == history and rows["previous_local_changes"] == old["local_changes"]
            and pin["design_sources"] == rows.get("design_sources", []), "incomplete historical credits")
    for section in ("local_changes", "contributions"):
        require(pin[section] == old[section] + rows[section], f"{section} differ from ledger")
        for change in rows[section]:
            require(re.fullmatch("[a-f0-9]{40}", change["integrated"]), "invalid public integration revision")
            git(db, "merge-base", "--is-ancestor", change["integrated"], engine)
    git(db, "show", f"{commit}:{GUIDE}/{pin['version']}.md")


def release_patch(db, dist, base, commit, tree, name):
    patch = git(db, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv",
                "--no-renames", "--src-prefix=a/", "--dst-prefix=b/", base, commit)
    require(apply(db, base, patch) == tree, f"{name} does not recreate the release tree")
    git(db, "apply", "--cached", "--reverse", "--whitespace=nowarn", "-", data=patch)
    base_tree = text(db, "rev-parse", base + "^{tree}")
    require(text(db, "write-tree") == base_tree, f"{name} does not restore its base tree")
    (dist / name).write_bytes(patch)
    return dict(file=name, base=base, base_tree=base_tree, result_commit=commit, result_tree=tree,
                sha256=hashlib.sha256(patch).hexdigest())


def package_012(db, commit, files, pin, args, dist):
    require(not args.asset, "the 0.12 source package takes its files from Git")
    version = pin["version"]
    current = pin["commit"] in (NANO_0122, NANO_0123, NANO_0124)
    previous = pin["previous_release"]
    if pin["commit"] in (NANO_0123, NANO_0124):
        require(args.branch == "zen5-5090-nano", "wrong Nano source branch")
    tag = "v0.12.0-zen5-5090-nano." + version.rsplit(".", 1)[1]
    stem = f"basalt-zen5-5090-nano-{version}"
    source = dist / (stem + ".tar.gz")
    linked = archive(db, commit, files, source, stem, pin)
    tree = text(db, "rev-parse", commit + "^{tree}")
    if current:
        upgrades = dict(upgrade=release_patch(db, dist, previous, commit, tree, f"nano-{version}-source.patch"),
                        upstream=release_patch(db, dist, UPSTREAM_012, commit, tree, f"nano-{version}-upstream.patch"))
        patch_info = upgrades["upgrade"]
    else:
        upgrade = dist / f"nano-{version}-source.patch"
        patch = git(db, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-renames", R12_RELEASE, commit)
        require(apply(db, R12_RELEASE, patch) == tree, "R12 upgrade did not recreate the release tree")
        upgrade.write_bytes(patch)
        patch_info = dict(file=upgrade.name, base=R12_RELEASE, result_tree=tree)
    for name in (*CONFIGS, VISION):
        data = git(db, "show", f"{commit}:{GUIDE}/{name}")
        config = json.loads(data)
        if current:
            require(data == git(db, "show", f"{previous}:{GUIDE}/{name}"), f"review changed profile {name}")
        require(config["server"]["host"] == "127.0.0.1" and len(config["models"]) == 1 and
                config["models"][0]["kv"] == ("int8" if name == VISION else "fp8") and
                config["models"][0].get("vision-stream", False) is (name == VISION), f"review {name}")
        (dist / name).write_bytes(data)
    guide = dist / f"basalt-nano-{version}-guide.zip"
    with tarfile.open(source, "r|gz") as tar, zipfile.ZipFile(guide, "x") as bundle:
        for item in tar:
            if not item.isfile():
                continue
            name = item.name[len(stem) + 1:]
            extra = current and (name.startswith("tools/nano-5090/") or name == "CONTRIBUTING.md" or name in linked)
            if extra or name.startswith(("docs/", "assets/")) or name in (PIN, "README.md", "LICENSE", "THIRD_PARTY_LICENSES"):
                info = zipfile.ZipInfo(guide.stem + "/" + name, time.gmtime(item.mtime)[:6])
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                bundle.writestr(info, tar.extractfile(item).read(), compress_type=zipfile.ZIP_DEFLATED)
    manifest = dict(name="Mistral 5 Nano on Basalt for Zen 5 and RTX 5090", tag=tag, version=version,
                    repository=REPO, branch=args.branch, release_commit=commit, release_tree=tree,
                    upstream=dict(repository=UPSTREAM, version="0.12.0", commit=UPSTREAM_012),
                    engine=pin, source=source.name, source_sha256=sha(source), guide=guide.name,
                    patch=patch_info,
                    profiles=[*CONFIGS, VISION], included_weights=False, included_binaries=False,
                    engram_default=False, gpu_validation=True, notes=GUIDE + "/" + version + ".md")
    if current:
        manifest.update(patches=upgrades, guide_sha256=sha(guide), basalt_version=pin["basalt_version"],
                        previous_release=dict(commit=previous, tag="v0.12.0-zen5-5090-nano." +
                                              {NANO_0121_RELEASE: "1", NANO_0122_RELEASE: "2",
                                               NANO_0123_RELEASE: "3"}[previous]),
                        checks=f"checks-{version}.json")
    (dist / "source.json").write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
    (dist / "SHA256SUMS").write_bytes("".join(f"{sha(p)}  {p.name}\n" for p in sorted(dist.iterdir())).encode())


def package(args):
    out = args.out.absolute()
    require(out.parent.is_dir() and not os.path.lexists(out), "use a new destination in an existing directory")
    with tempfile.TemporaryDirectory(prefix=".nano-", dir=out.parent) as staging:
        tmp = Path(staging)
        db, commit, pin = private_index(args.repo, args.commit, tmp)
        files = listing(db, commit)
        dist = tmp / "dist"
        dist.mkdir()
        if pin and pin["commit"] in (NANO_012, NANO_0122, NANO_0123, NANO_0124):
            package_012(db, commit, files, pin, args, dist)
            require(not os.path.lexists(out), "destination appeared during packaging")
            dist.rename(out)
            print(f"{commit}   {len(files)} tracked files   {out}")
            return
        ids = patches(db, commit, dist, pin)
        assets(db, commit, files, dist, args.asset)
        comparisons = json.loads((dist / "upstream-results.json").read_bytes())
        a, b = (comparisons["binaries"][k] for k in ("upstream", "preview"))
        require(a["commit"] == MAIN and b["commit"] == R3 and b["tree"] == TREE and
                a["cmake"] == b["cmake"] and a["build"] == b["build"], "native comparison mismatch")
        edition = {R4: 4, R5: 5, R6: 6, R9: 9, R10: 10, R11: 11, R12: 12}[pin["commit"]] if pin else 3
        if edition == 9:
            r9_assets(db, commit, files, dist, pin)
        elif edition == 10:
            r10_assets(db, commit, files, dist, pin)
        elif edition == 11:
            r11_assets(db, commit, files, dist, pin)
        elif edition == 12:
            r12_assets(db, commit, files, dist, pin)
        stem = f"basalt-zen5-5090-nano-0.11.0.{edition}"
        tar = dist / (stem + ".tar.gz")
        archive(db, commit, files, tar, stem, pin)
        manifest = {
            "name": "Mistral 5 Nano on Basalt for Zen 5 and RTX 5090", "tag": f"v0.11.0-zen5-5090-nano.{edition}", "version": "0.11.0",
            "date": "2026-12-25", "repository": REPO, "branch": args.branch, "release_commit": commit,
            "release_tree": text(db, "rev-parse", commit + "^{tree}"), "archive": tar.name,
            "upstream": dict(repository=UPSTREAM, release="v0.11.0", commit=BASE),
            "comparison_upstream": dict(repository=UPSTREAM, commit=MAIN, tree=a["tree"]),
            "tested_commit": R3, "tested_tree": TREE, "patches": ids,
            "pack": comparisons["model"], "included_weights": False, "included_binaries": False,
            "native_build": dict(pgo=False, bolt=False, engine_sha256=b["basalt_sha256"],
                                 bench_sha256=b["bench_sha256"], details="upstream-results.json"),
            "profiled_build": dict(pgo=True, bolt=True,
                engine_sha256="532681f94a29ebbf3e2f7949345cf8ac1a2ab4e6145590b504ffbce4343bfc18",
                details=GUIDE + "/profiles.md"),
            "platform": dict(host="AMD EPYC 4585PX", ram_GiB=48, gpu="NVIDIA GeForce RTX 5090",
                             gpu_power_limit_W=600, sm="120-real", os="CachyOS 7.4.0-3-cachyos-epyc-nano-bb",
                             driver="620.85.02", cuda="13.5.79", gcc="16.2.1", cmake="3.31.6"),
            "artifacts_sha256": {p.name: sha(p) for p in sorted(dist.iterdir())},
        }
        if pin:
            historical = ("comparison_upstream", "tested_commit", "tested_tree", "native_build",
                          "profiled_build", "platform")
            manifest["r3_reference"] = {key: manifest.pop(key) for key in historical}
            manifest.update(date=text(db, "show", "-s", "--format=%cs", commit),
                            engine_commit=pin["commit"], engine_tree=pin["tree"],
                            engine_inputs_sha256=pin["inputs_sha256"], contributions=pin["contributions"])
        if edition >= 5:
            manifest.update(native_commit=pin["native_commit"], native_tree=pin["native_tree"],
                            upgrade_from={5: R4_RELEASE, 6: R5_RELEASE, 9: R6_RELEASE, 10: R9_RELEASE, 11: R10_RELEASE, 12: R11_RELEASE}[edition],
                            previous_contributions=json.loads(
                                git(db, "show", f"{R4_RELEASE}:{PIN}"))["contributions"])
            for name in ("r5-checks.json", "r5-comparison.json", "r5-requests.csv"):
                require((dist / name).is_file(), f"missing R5 evidence {name}")
            checks = json.loads((dist / "r5-checks.json").read_bytes())
            require((checks["baseline"], checks["native"], checks["server"]) == (R4, R5_NATIVE, R5),
                    "unexpected R5 measurement revisions")
        if edition >= 6:
            r5 = json.loads(git(db, "show", f"{R5_RELEASE}:{PIN}"))
            manifest["previous_contributions"].extend(r5["contributions"])
            require(f"{GUIDE}/r6.md" in files, "missing R6 guide")
            for name in ("r6-checks.json", "r6-comparison.json", "r6-requests.csv"):
                require(f"{GUIDE}/{name}" in files and (dist / name).is_file(), f"missing R6 evidence {name}")
            checks = json.loads((dist / "r6-checks.json").read_bytes())
            require((checks["baseline"], checks["candidate"]) == (R5_NATIVE, R6),
                    "unexpected R6 measurement revisions")
        if edition >= 9:
            r6 = json.loads(git(db, "show", f"{R6_RELEASE}:{PIN}"))
            manifest["previous_contributions"].extend(r6["contributions"])
            manifest["attributions"] = pin["attributions"]
            if edition >= 10:
                r9 = json.loads(git(db, "show", f"{R9_RELEASE}:{PIN}"))
                manifest["previous_contributions"].extend(r9["contributions"])
                manifest["native_provenance"] = pin["native_provenance"]
            if edition >= 11:
                r10 = json.loads(git(db, "show", f"{R10_RELEASE}:{PIN}"))
                manifest["previous_contributions"].extend(r10["contributions"])
            if edition == 12:
                r11 = json.loads(git(db, "show", f"{R11_RELEASE}:{PIN}"))
                manifest["previous_contributions"].extend(r11["contributions"])
                manifest["feature_comparison"] = dict(repository=UPSTREAM, branch="main", commit=R12_FEATURE_MAIN,
                                                      tree=R12_FEATURE_TREE, scope="source")
                manifest["measured_build"] = dict(engine_sha256=R12_BOLT, pgo=True, bolt=True,
                                                  commit=R12_TESTED, tree=R12_TESTED_TREE,
                                                  details=GUIDE + "/r12-results.md")
            if edition == 11:
                manifest["feature_comparison"] = dict(repository=UPSTREAM, branch="main", commit=FEATURE_MAIN,
                                                     tree=FEATURE_MAIN_TREE, scope="source")
            ledger = json.loads((dist / f"r{edition}-attributions.json").read_bytes())
            require(manifest["previous_contributions"] == ledger["previous_manifest_contributions"],
                    "inconsistent legacy contribution records")
        (dist / "source.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        sums = "".join(f"{sha(p)}  {p.name}\n" for p in sorted(dist.iterdir()))
        (dist / "SHA256SUMS").write_text(sums)
        require(not os.path.lexists(out), "destination appeared during packaging")
        dist.rename(out)
    print(f"{commit}   {len(files)} tracked files   {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--branch", default="zen5-5090-nano")
    parser.add_argument("--out", type=Path, required=True, help="new directory to create")
    parser.add_argument("--asset", action="append", default=[], metavar="NAME[=FILE]",
                        help="extra JSON or CSV from the guide, or a named local file")
    package(parser.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        sys.exit(f"package: {error}")
