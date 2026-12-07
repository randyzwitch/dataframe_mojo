"""Runner sensitivity: discovery, quoting, sharding, capability skips and continuation."""
from std.testing import TestSuite, assert_equal, assert_true, assert_raises
from std.ffi import external_call
from std.sys import CompilationTarget
from tests.support.mapped_pages import assert_mapped_page, assert_unmapped_page
from dataframe.json.value import JsonValue
from tests.tooling.suite_policy import (
    SuitePolicy,
    CapabilityRequirement,
    ContractGroup,
    empty_policy,
    policy_from,
)
from tests.tooling.contract_runner import (
    RunnerOptions,
    execute_suite,
    temporary_directory,
    write_text,
    read_text,
    run_command,
    capture,
    cases_for,
    selected_modules,
    validate_policy,
    generate_driver,
    shard_cases,
)


def _root() raises -> String:
    var root = temporary_directory("/tmp/df-contract-runner-selftest")
    run_command(
        [
            "mkdir",
            "-p",
            root + "/tests/public_contracts",
            root + "/tests/storage_ownership",
        ]
    )
    for area in ["public_contracts", "storage_ownership"]:
        write_text(
            root + "/tests/" + area + "/test_operations.mojo",
            "def test_contract() raises:\n    pass\n",
        )
    return root^


def _policy() -> SuitePolicy:
    var policy = empty_policy()
    policy.groups = [
        ContractGroup(
            "public", ["tests/public_contracts/test_operations.mojo"]
        ),
        ContractGroup(
            "storage", ["tests/storage_ownership/test_operations.mojo"]
        ),
    ]
    return policy^


def test_discovery_contract_selection_and_generated_aliases_are_exact() raises:
    var root = _root()
    var policy = _policy()
    var public = cases_for(root, "public")
    var storage = cases_for(root, "storage")
    assert_equal(
        public, ["tests/public_contracts/test_operations.mojo::test_contract"]
    )
    assert_equal(
        storage, ["tests/storage_ownership/test_operations.mojo::test_contract"]
    )
    assert_equal(
        selected_modules(policy, ["public"]),
        ["tests/public_contracts/test_operations.mojo"],
    )
    assert_equal(len(selected_modules(policy, ["public", "storage"])), 2)
    with assert_raises():
        _ = selected_modules(policy, ["unknown"])
    var generated = generate_driver(
        ["public", "storage"],
        [public.copy(), storage.copy()],
        root + "/driver",
    )
    assert_true(
        "from tests.public_contracts.test_operations import test_contract as public__test_operations__test_contract"
        in generated
    )
    assert_true(
        "from tests.storage_ownership.test_operations import test_contract as storage__test_operations__test_contract"
        in generated
    )
    assert_true('failed.append("public")' in generated)
    var extra = root + "/tests/public_contracts/test_extra.mojo"
    write_text(extra, "def test_unmapped() raises:\n    pass\n")
    assert_equal(len(cases_for(root, "public")), 2)
    assert_equal(len(validate_policy(policy, root)), 3)
    write_text(extra, "def test_parameterized(value: Int) raises:\n    pass\n")
    with assert_raises(contains="Unsupported test entry signature"):
        _ = cases_for(root, "public")
    write_text(
        extra,
        "def test_same() raises:\n    pass\ndef test_same() raises:\n    pass\n",
    )
    with assert_raises(contains="Duplicate test entry"):
        _ = cases_for(root, "public")
    write_text(extra, "def test_unmapped() raises:\n    pass\n")
    var entry = "tests/public_contracts/test_operations.mojo::test_contract"
    policy.requirements.append(CapabilityRequirement("missing", "metal"))
    with assert_raises(contains="Stale capability requirement"):
        _ = validate_policy(policy, root)
    policy.requirements[0].entry = entry
    with assert_raises(contains="Unknown required capability"):
        _ = validate_policy(policy, root)
    policy.requirements = List[CapabilityRequirement]()
    policy.groups[0].modules.append("tests/public_contracts/missing.mojo")
    with assert_raises(contains="Stale or duplicate contract module"):
        _ = validate_policy(policy, root)


def test_process_arguments_are_literal_and_wait_statuses_retain_failures() raises:
    var payload = String(
        "apostrophe ' and spaces; $(printf injected) `printf injected`\nsecond line"
    )
    var echoed = capture(["printf", "%s", payload.copy()])
    assert_equal(echoed[0], 0)
    assert_equal(echoed[1], payload)
    assert_equal(capture(["sh", "-c", "exit 42"])[0], 42)
    assert_equal(capture(["sh", "-c", "kill -ILL $$"])[0], 132)


def test_module_shards_cover_each_entry_once_and_validate_indices() raises:
    var entries: List[String] = [
        "a.mojo::test_first",
        "a.mojo::test_second",
        "b.mojo::test_first",
        "b.mojo::test_second",
        "c.mojo::test_only",
    ]
    assert_equal(shard_cases(entries, 0, 1), entries)
    assert_equal(
        shard_cases(entries, 0, 2), [entries[0], entries[1], entries[4]]
    )
    assert_equal(shard_cases(entries, 1, 2), [entries[2], entries[3]])
    for count in range(1, 5):
        var occurrences = List[Int](length=len(entries), fill=0)
        for index in range(count):
            for entry in shard_cases(entries, index, count):
                for row in range(len(entries)):
                    if entry == entries[row]:
                        occurrences[row] += 1
        assert_equal(occurrences, List[Int](length=len(entries), fill=1))
    for invalid in [(-1, 2), (2, 2), (0, 0), (0, -1)]:
        with assert_raises(contains="Shard count must be positive"):
            _ = shard_cases(entries, invalid[0], invalid[1])


def _compiler(root: String, scenario: String) raises -> String:
    var path = root + "/fixture-compiler"
    var script = String(
        '#!/bin/sh\nset -eu\nif [ "$1" = --version ]; then printf \'fixture compiler\\n\'; exit 0; fi\nsource=\noutput=\nwhile [ $# -gt 0 ]; do\n  case "$1" in\n    -o) output=$2; shift 2 ;;\n    *.mojo) source=$1; shift ;;\n    *) shift ;;\n  esac\ndone\ncode=0\ncase "$(cat "$source")" in\n  *public_contracts*)\n'
    )
    if scenario == "compile":
        script += "    exit 3\n"
    elif scenario == "execute":
        script += "    code=4\n"
    script += (
        '    ;;\nesac\nprintf \'#!/bin/sh\\nexit %s\\n\' "$code" > "$output"\nchmod'
        ' +x "$output"\n'
    )
    write_text(path, script)
    run_command(["chmod", "+x", path])
    return path^


def _run_fixture(root: String, scenario: String) raises -> JsonValue:
    var failed = False
    try:
        _ = execute_suite(
            RunnerOptions(
                root.copy(),
                ["public", "storage"],
                List[String](),
                root + "/output",
                _compiler(root, scenario),
            ),
            _policy(),
        )
    except error:
        if "Contract suite failure; provenance:" not in String(error):
            raise error
        failed = True
    assert_equal(failed, scenario in ["compile", "execute"])
    var listing = capture(
        ["find", root + "/output", "-name", "run.metadata", "-type", "f"]
    )
    assert_equal(listing[0], 0)
    return JsonValue(read_text(String(listing[1].strip())))


def test_compile_and_execution_failures_do_not_hide_later_areas() raises:
    for scenario in ["none", "compile", "execute"]:
        var metadata = _run_fixture(_root(), scenario)
        var events = metadata.get("events").items()
        assert_equal(len(events), 3 if scenario == "compile" else 4)
        assert_equal(events[len(events) - 1].get("label").string(), "storage")
        assert_equal(events[len(events) - 1].get("phase").string(), "execute")
        assert_equal(events[len(events) - 1].get("exit_code").text, "0")
        assert_equal(metadata.get("compiler").string(), "fixture compiler")
        var failures = metadata.get("failed").items()
        assert_equal(len(failures), 0 if scenario == "none" else 1)
        if failures:
            assert_equal(failures[0].string(), "public:" + scenario)


def test_sharded_runs_preserve_ordinary_and_capability_outcomes() raises:
    var root = _root()
    var policy = _policy()
    write_text(
        root + "/tests/public_contracts/test_second.mojo",
        "def test_second() raises:\n    pass\n",
    )
    write_text(
        root + "/tests/public_contracts/test_optional.mojo",
        "def test_optional() raises:\n    pass\n",
    )
    policy.capabilities.append("metal")
    policy.requirements.append(
        CapabilityRequirement(
            "tests/public_contracts/test_optional.mojo::test_optional",
            "metal",
        )
    )
    var ordinary = 0
    var skipped = 0
    for index in range(2):
        var path = execute_suite(
            RunnerOptions(
                root,
                ["public"],
                List[String](),
                root + "/output",
                _compiler(root, "none"),
                shard_index=index,
                shard_count=2,
            ),
            policy,
        )
        var metadata = JsonValue(read_text(path))
        assert_equal(metadata.get("shard_index").text, String(index))
        assert_equal(metadata.get("shard_count").text, "2")
        if index == 0:
            ordinary += len(metadata.get("cases").get("public").items())
        skipped += len(metadata.get("skipped_capability_cases").items())
        assert_equal(len(metadata.get("failed").items()), 0)
    # Three modules in sorted order (operations, optional, second): the
    # capability-gated one is skipped, the other two run once each.
    assert_equal(ordinary, 2)
    assert_equal(skipped, 1)


def test_capability_requirements_omit_imports_and_record_skips_separately() raises:
    var root = _root()
    var optional = String(
        "tests/public_contracts/test_optional.mojo::test_optional"
    )
    write_text(
        root + "/tests/public_contracts/test_optional.mojo",
        "def test_optional() raises:\n    pass\n",
    )
    var policy = _policy()
    policy.capabilities = ["metal"]
    policy.requirements.append(CapabilityRequirement(optional.copy(), "metal"))
    var compiler = _compiler(root, "none")
    var metadata = execute_suite(
        RunnerOptions(
            root.copy(),
            ["public", "storage"],
            List[String](),
            root + "/output",
            compiler.copy(),
        ),
        policy,
    )
    var data = JsonValue(read_text(metadata))
    assert_equal(len(data.get("skipped_capability_cases").items()), 1)
    assert_equal(
        data.get("skipped_capability_cases").items()[0].string(), optional
    )
    assert_equal(len(data.get("cases").get("public").items()), 1)
    metadata = execute_suite(
        RunnerOptions(
            root.copy(),
            ["public", "storage"],
            List[String](),
            root + "/output",
            compiler.copy(),
            ["metal"],
        ),
        policy,
    )
    data = JsonValue(read_text(metadata))
    assert_equal(len(data.get("skipped_capability_cases").items()), 0)
    assert_equal(len(data.get("cases").get("public").items()), 2)
    with assert_raises(contains="Unknown runtime capability"):
        _ = execute_suite(
            RunnerOptions(
                root.copy(),
                ["public"],
                List[String](),
                root + "/output",
                compiler.copy(),
                ["typo"],
            ),
            policy,
        )
    with assert_raises(contains="Unknown provider"):
        _ = execute_suite(
            RunnerOptions(
                root.copy(),
                ["public"],
                List[String](),
                root + "/output",
                compiler.copy(),
                List[String](),
                "nowhere",
            ),
            policy,
        )


def test_mapping_probe_rejects_mapped_pages_and_observes_each_unmap() raises:
    var page = Int(external_call["getpagesize", Int32]())
    var anonymous = 0x1000 if CompilationTarget.is_macos() else 0x20
    var region = external_call["mmap", Int](
        Int(0), 2 * page, Int32(3), Int32(anonymous | 2), Int32(-1), Int(0)
    )
    assert_true(region != -1)
    # Do not touch the pages first: mapped, nonresident pages must not be
    # mistaken for released memory by a residency-only check.
    assert_mapped_page(region)
    assert_mapped_page(region + page)
    with assert_raises(
        contains="producer backing page must really be unmapped"
    ):
        assert_unmapped_page(region)
    assert_equal(external_call["munmap", Int32](region, page), Int32(0))
    assert_unmapped_page(region)
    assert_mapped_page(region + page)
    assert_equal(external_call["munmap", Int32](region + page, page), Int32(0))
    assert_unmapped_page(region + page)
    with assert_raises(contains="source page must be mapped"):
        assert_mapped_page(region)


def test_policy_markers_attach_to_the_next_test_and_reject_strays() raises:
    var root = temporary_directory("/tmp/df-contract-runner-selftest")
    write_text(
        root + "/test_a.mojo",
        (
            '"""Module."""\n# contract-group: zeta\n# contract-group:'
            " alpha\n\n\n# requires: metal\n# requires: mojo_gpu\ndef"
            " test_gpu() raises:\n    pass\n\n\ndef test_plain() raises:\n"
            "    # requires: metal\n    pass\n"
        ),
    )
    var policy = policy_from(root)
    var module = root + "/test_a.mojo"
    assert_equal(len(policy.requirements), 2)
    assert_equal(policy.requirements[0].entry, module + "::test_gpu")
    assert_equal(policy.requirements[0].capability, "metal")
    assert_equal(policy.requirements[1].capability, "mojo_gpu")
    assert_equal(len(policy.groups), 2)
    assert_equal(policy.groups[0].name, "alpha")
    assert_equal(policy.groups[1].name, "zeta")
    assert_equal(policy.groups[1].modules, [module])
    write_text(
        root + "/test_b.mojo",
        "# requires: metal\nvar stray = 1\n\ndef test_x() raises:\n    pass\n",
    )
    with assert_raises(contains="directly above"):
        _ = policy_from(root)


def main() raises:
    var suite = TestSuite()
    suite.test[
        test_discovery_contract_selection_and_generated_aliases_are_exact
    ]()
    suite.test[
        test_process_arguments_are_literal_and_wait_statuses_retain_failures
    ]()
    suite.test[test_module_shards_cover_each_entry_once_and_validate_indices]()
    suite.test[test_sharded_runs_preserve_ordinary_and_capability_outcomes]()
    suite.test[test_compile_and_execution_failures_do_not_hide_later_areas]()
    suite.test[
        test_capability_requirements_omit_imports_and_record_skips_separately
    ]()
    suite.test[
        test_mapping_probe_rejects_mapped_pages_and_observes_each_unmap
    ]()
    suite.test[test_policy_markers_attach_to_the_next_test_and_reject_strays]()
    suite^.run()
