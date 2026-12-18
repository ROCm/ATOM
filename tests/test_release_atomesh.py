# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The atomesh wheel release (.github/workflows/atomesh-release.yaml).

The wheel goes into other projects' images, pinned by version and sha256. So
a commit has one version, a published version is never replaced, the wheel
names no dependency and carries one executable that links no libpython, and
atomesh's tags are not read as ATOM versions.

Not named test_atomesh_*.py: the ATOMesh benchmark workflow loads the files of
that name with `unittest discover`, on a runner that has pyyaml and no pytest.
These tests are pytest's, and the unit test job runs them."""

import calendar
import importlib.util
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import tomllib
import yaml
from packaging.version import Version

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / ".github" / "scripts" / "atomesh_release"
WORKFLOWS = REPO / ".github" / "workflows"
MESH_MANIFEST = REPO / "atom" / "mesh" / "Cargo.toml"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


resolve_version = _script("resolve_version")
check_wheel = _script("check_wheel")
router_features = _script("router_features")

RELEASE = yaml.safe_load((WORKFLOWS / "atomesh-release.yaml").read_text("utf-8"))
COMMIT = "9d26ba86c0e1f6f3a1b2c3d4e5f60718293a4b5c"
MINUTE = calendar.timegm((2026, 12, 7, 7, 1, 59))  # 2026-12-07 07:01:59 UTC


# ── versions ─────────────────────────────────────────────────────────────────


def test_a_release_is_the_cargo_version_and_a_dev_build_the_commits_minute():
    release = resolve_version.resolve("release", "0.2.0", MINUTE, set())
    assert (release.version, release.tag) == ("0.2.0", "atomesh-v0.2.0")
    assert (release.prerelease, release.publish) == (False, True)

    dev = resolve_version.resolve("dev", "0.2.0", MINUTE, set())
    assert dev.version == "0.2.0.dev202612070701"
    assert dev.tag == "atomesh-v0.2.0.dev202612070701"
    assert (dev.prerelease, dev.publish) == (True, True)

    unpublished = resolve_version.resolve("none", "0.2.0", MINUTE, set())
    assert (unpublished.version, unpublished.publish) == (dev.version, False)


def test_a_later_commit_sorts_later_and_every_dev_build_before_its_release():
    earlier = resolve_version.resolve("dev", "0.2.0", MINUTE, set()).version
    later = resolve_version.resolve("dev", "0.2.0", MINUTE + 60, set()).version
    assert Version(earlier) < Version(later) < Version("0.2.0")
    # Public versions: a package index refuses a local segment.
    assert Version(earlier).local is None


@pytest.mark.parametrize(
    "release_type, tags, said",
    [
        ("release", {"atomesh-v0.2.0"}, "never replaced"),
        ("dev", {"atomesh-v0.2.0"}, "sorts before it"),
        ("dev", {"atomesh-v0.2.0.dev202612070701"}, "already published"),
        ("nightly", set(), "not one of"),
    ],
)
def test_a_published_version_is_not_published_again(release_type, tags, said):
    with pytest.raises(resolve_version.VersionError, match=said):
        resolve_version.resolve(release_type, "0.2.0", MINUTE, tags)


def test_a_build_that_publishes_nothing_is_never_refused():
    tags = {"atomesh-v0.2.0", "atomesh-v0.2.0.dev202612070701"}
    assert not resolve_version.resolve("none", "0.2.0", MINUTE, tags).publish


def test_the_crates_version_is_a_plain_release_version(tmp_path):
    assert re.fullmatch(r"\d+\.\d+\.\d+", resolve_version.cargo_version(MESH_MANIFEST))
    manifest = tmp_path / "Cargo.toml"
    manifest.write_text('[package]\nname = "atomesh"\nversion = "0.2.0-rc.1"\n')
    with pytest.raises(resolve_version.VersionError, match="not X.Y.Z"):
        resolve_version.cargo_version(manifest)


def test_the_cli_writes_the_workflows_outputs(tmp_path, capsys):
    tags = tmp_path / "tags.txt"
    tags.write_text("atomesh-v0.1.9\n")
    arguments = ["--cargo-toml", str(MESH_MANIFEST)]
    arguments += ["--commit-epoch", str(MINUTE), "--tags-file", str(tags)]
    assert resolve_version.main(["--release-type", "dev", *arguments]) == 0
    outputs = dict(line.split("=", 1) for line in capsys.readouterr().out.split())
    assert outputs["tag"] == f"atomesh-v{outputs['version']}"
    assert outputs["version"].endswith(".dev202612070701")
    assert (outputs["prerelease"], outputs["publish"]) == ("true", "true")


# ── the router alone ─────────────────────────────────────────────────────────


def test_the_wheel_is_every_default_feature_but_the_token_bridge():
    manifest = tomllib.loads(MESH_MANIFEST.read_text("utf-8"))
    default = manifest["features"]["default"]
    assert "python" in default
    assert router_features.router_features(MESH_MANIFEST) == [
        feature for feature in default if feature != "python"
    ]
    # pyo3, which links libpython, comes with that feature and no other.
    assert manifest["dependencies"]["pyo3"]["optional"] is True
    enabling = [
        name
        for name, enables in manifest["features"].items()
        if any("pyo3" in item for item in enables)
    ]
    assert enabling == ["python"]


def test_a_commit_without_the_feature_is_not_built_as_the_wheel(tmp_path, capsys):
    manifest = tmp_path / "Cargo.toml"
    manifest.write_text('[features]\ndefault = ["grpc-client"]\ngrpc-client = []\n')
    with pytest.raises(router_features.FeatureError, match="predates"):
        router_features.router_features(manifest)
    assert router_features.main([str(manifest)]) == 1
    assert router_features.main([str(MESH_MANIFEST)]) == 0
    assert "python" not in capsys.readouterr().out.split(",")


def test_the_router_alone_is_built_for_the_wheel_and_checked_on_pull_requests():
    build = (SCRIPTS / "build_wheel.sh").read_text("utf-8")
    assert "router_features.py" in build and "--no-default-features" in build
    # A commit from before the feature fails in the plan, before any build.
    plan = "\n".join(s.get("run", "") for s in RELEASE["jobs"]["plan"]["steps"])
    assert "router_features.py" in plan

    tests = yaml.safe_load(
        (WORKFLOWS / "atomesh-mocker-benchmark.yaml").read_text("utf-8")
    )
    steps = tests["jobs"]["run_atomesh_test_harness"]["steps"]
    (check,) = [s for s in steps if s.get("name", "").endswith("token bridge")]
    assert "router_features.py" in check["run"]
    assert "--no-default-features" in check["run"] and "--tests" in check["run"]
    # A change to the feature list runs those tests.
    script = ".github/scripts/atomesh_release/router_features.py"
    assert script in tests[True]["push"]["paths"]
    scope = tests["jobs"]["unit-test-scope"]["steps"][0]["env"]["PATHS_INCLUDE"]
    assert script in scope.split()


# ── the wheel ────────────────────────────────────────────────────────────────

VERSION = "0.2.0.dev202612070701"
GOOD_ELF = check_wheel.ElfFacts(
    needed=frozenset({"libgcc_s.so.1", "libm.so.6", "libc.so.6"}),
    run_paths=(),
    glibc=(2, 34),
)


def _wheel(directory, *, metadata="", extra=(), drop=(), tag="py3-none", name=None):
    """An atomesh wheel as maturin lays one out, with changes."""
    dist_info = f"atomesh-{VERSION}.dist-info"
    files = {
        f"atomesh-{VERSION}.data/scripts/atomesh": "\x7fELF",
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.4\nName: atomesh\nVersion: {VERSION}\n"
            f"Project-URL: Source, https://github.com/ROCm/ATOM/tree/{COMMIT}/atom/mesh\n"
            f"{metadata}"
        ),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nRoot-Is-Purelib: false\n"
            f"Tag: {tag}-manylinux_2_34_x86_64\n"
        ),
        f"{dist_info}/RECORD": "",
        f"{dist_info}/licenses/LICENSE": "Apache",
        f"{dist_info}/licenses/NOTICE": "Atomesh",
        f"{dist_info}/sboms/atomesh.cyclonedx.json": "{}",
    }
    files.update(dict.fromkeys(extra, ""))
    for path in drop:
        del files[f"{dist_info}/{path}"]
    name = name or f"atomesh-{VERSION}-py3-none-manylinux_2_34_x86_64.whl"
    wheel = directory / name
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, text in files.items():
            archive.writestr(path, text)
    return wheel


@pytest.fixture
def elf(monkeypatch):
    """What the executable asks the dynamic linker for, set by the test."""

    def use(**changes):
        facts = check_wheel.ElfFacts(
            **{
                "needed": GOOD_ELF.needed,
                "run_paths": GOOD_ELF.run_paths,
                "glibc": GOOD_ELF.glibc,
                **changes,
            }
        )
        monkeypatch.setattr(check_wheel, "elf_facts", lambda path: facts)

    use()
    return use


def test_the_wheel_maturin_builds_passes(tmp_path, elf):
    assert check_wheel.problems(_wheel(tmp_path), VERSION, COMMIT) == []


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"metadata": "Requires-Dist: transformers>=5\n"}, "Requires-Dist"),
        ({"extra": ["atomesh_runner/__init__.py"]}, "atomesh_runner/__init__.py"),
        ({"drop": ["licenses/NOTICE"]}, "lacks"),
        # A wheel for one CPython: built with the token bridge.
        ({"tag": "cp312-cp312"}, "WHEEL is tagged"),
        (
            {"name": f"atomesh-{VERSION}-cp314-cp314-manylinux_2_34_x86_64.whl"},
            "not named",
        ),
    ],
)
def test_a_wheel_that_could_change_the_image_is_refused(tmp_path, elf, changes, said):
    found = check_wheel.problems(_wheel(tmp_path, **changes), VERSION, COMMIT)
    assert any(said in problem for problem in found), found


@pytest.mark.parametrize(
    "facts, said",
    [
        # It would start only beside that one CPython, and say so nowhere.
        (
            {"needed": GOOD_ELF.needed | {"libpython3.14.so.1.0"}},
            "links libpython3.14.so.1.0",
        ),
        ({"needed": GOOD_ELF.needed | {"libssl.so.3"}}, "needs libssl.so.3"),
        ({"run_paths": ("$ORIGIN/../lib",)}, "run path"),
        ({"glibc": (2, 38)}, "GLIBC_2.38"),
    ],
)
def test_an_executable_that_asks_for_more_than_its_tag_is_refused(
    tmp_path, elf, facts, said
):
    elf(**facts)
    found = check_wheel.problems(_wheel(tmp_path), VERSION, COMMIT)
    assert any(said in problem for problem in found), found


def test_the_wheel_names_its_version_and_commit(tmp_path, elf):
    wheel = _wheel(tmp_path)
    assert any("is version" in p for p in check_wheel.problems(wheel, "0.2.0"))
    other = "f" * 40
    assert any("commit" in p for p in check_wheel.problems(wheel, VERSION, other))


# ── the workflow ─────────────────────────────────────────────────────────────


def _run_scripts(job: str) -> str:
    return "\n".join(step.get("run", "") for step in RELEASE["jobs"][job]["steps"])


def test_atomesh_is_built_with_the_images_rust():
    pinned = {RELEASE["env"]["RUST_VERSION"]}
    for dockerfile in ("Dockerfile", "atom_release.dockerfile"):
        text = (REPO / "docker" / dockerfile).read_text("utf-8")
        pinned.add(re.search(r'^ARG RUST_VERSION="([^"]+)"', text, re.MULTILINE)[1])
    assert len(pinned) == 1, pinned


def test_every_image_the_release_runs_in_is_pinned():
    env = RELEASE["env"]
    images = [env["BUILD_IMAGE"], env["BARE_IMAGE"], *env["SMOKE_IMAGES"].split()]
    for image in images:
        assert re.fullmatch(r"[a-z]+:[\w.-]+@sha256:[0-9a-f]{64}", image), image
    # The CPythons of the images the wheel is for: ATOM's and SGLang's, vLLM's.
    smoke = env["SMOKE_IMAGES"]
    assert "python:3.12-" in smoke and "python:3.14-" in smoke
    # And none at all, on the oldest glibc of the wheel's tag (2.35 >= 2.34).
    assert env["BARE_IMAGE"].startswith("ubuntu:22.04@") and env["MANYLINUX"] == "2_34"


def test_only_a_maintainer_publishes_and_only_the_publish_job_can_write():
    step = yaml.safe_load(
        (REPO / ".github/scripts/authorize_dispatch_step.yaml").read_text("utf-8")
    )
    jobs = RELEASE["jobs"]
    assert jobs["authorize"]["steps"] == [step]
    assert jobs["plan"]["needs"] == ["authorize"]
    assert jobs["build"]["needs"] == ["plan"]
    assert set(jobs["publish"]["needs"]) == {"plan", "build"}
    assert RELEASE["permissions"] == {"contents": "read"}
    writers = [
        name
        for name, job in jobs.items()
        if "write" in (job.get("permissions") or {}).values()
    ]
    assert writers == ["publish"]
    # Nothing here takes a self-hosted runner: no GPU, no cached image.
    assert {job["runs-on"] for job in jobs.values()} == {"ubuntu-latest"}


def test_a_published_version_is_never_replaced_and_latest_stays_atoms():
    publish = _run_scripts("publish")
    assert "--clobber" not in publish and "release upload" not in publish
    refuse, create = publish.index("already exists"), publish.index("release create")
    assert refuse < create
    assert "--latest=false" in publish
    assert "needs.plan.outputs.publish == 'true'" in RELEASE["jobs"]["publish"]["if"]
    # One wheel, for every Python.
    assert "atomesh-${VERSION}-py3-none-manylinux_${MANYLINUX}_x86_64.whl" in publish


def test_the_wheel_is_checked_and_run_before_it_is_uploaded():
    steps = [step.get("name", "") for step in RELEASE["jobs"]["build"]["steps"]]
    order = [
        "Build the wheel",
        "Check the wheel",
        "Install the wheel and route through it",
        "Run the executable where there is no Python",
        "Upload the wheel",
    ]
    assert [name for name in steps if name in order] == order
    build = _run_scripts("build")
    assert "check_wheel.py" in build and "smoke.sh" in build
    assert build.count("--network=none") == 2
    assert "! command -v python3" in build


def test_atomesh_tags_are_not_read_as_atom_versions():
    """A commit after atomesh-v0.2.0 would otherwise be ATOM 0.2.1.devN."""
    scm = tomllib.loads((REPO / "pyproject.toml").read_text("utf-8"))["tool"][
        "setuptools_scm"
    ]
    command = scm["git_describe_command"]
    assert command[command.index("--match") + 1] == "v[0-9]*"
    release = (WORKFLOWS / "atom-release.yaml").read_text("utf-8")
    describes = re.findall(r"\$\(git describe[^)]*\)", release)
    assert describes and all("--match 'v[0-9]*'" in line for line in describes)
    # And ATOM's own release automation starts on ATOM's tags alone.
    automation = yaml.safe_load(
        (WORKFLOWS / "atom-release-automation.yaml").read_text("utf-8")
    )
    assert automation[True]["push"]["tags"] == ["v*"]
    assert not resolve_version.TAG_PREFIX.startswith("v")


# ── the scripts ──────────────────────────────────────────────────────────────


def test_the_flags_recipes_use_are_listed_once():
    lines = (SCRIPTS / "launch_flags.txt").read_text("utf-8").splitlines()
    flags = [line for line in lines if line and not line.startswith("#")]
    assert flags and len(flags) == len(set(flags))
    assert all(re.fullmatch(r"--[a-z][a-z-]*[a-z]", flag) for flag in flags)
    assert {"--pd-disaggregation", "--backend", "--decode"} <= set(flags)


@pytest.mark.parametrize("script", ["build_wheel.sh", "smoke.sh"])
def test_the_shell_scripts_parse(script):
    subprocess.run(["bash", "-n", str(SCRIPTS / script)], check=True)


def test_the_wheel_has_no_dependency_by_construction():
    """The pyproject.toml the build writes names none, and is the bin kind."""
    build = (SCRIPTS / "build_wheel.sh").read_text("utf-8")
    pyproject = build.split("cat > pyproject.toml <<EOF\n", 1)[1].split("\nEOF\n")[0]
    assert 'bindings = "bin"' in pyproject
    assert "dependencies" not in pyproject
    assert "--locked" in build
