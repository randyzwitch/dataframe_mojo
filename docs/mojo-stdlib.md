# Building with the pinned Mojo standard library

The November 30 Mojo nightly can fail to link a DataFrame program on Apple M1
when an instantiated SIMD cast from `Int128` to `Float16` requires
`___floattihf`. The pinned standard library handles those signed and unsigned
128-bit casts with operations available on the target. The source pin records
the fork, full revision, upstream base and SHA-256 of the expected
`std.mojoc`. The default DataFrame package build uses the locked SDK.
[Source pin](../dependencies/mojo-stdlib.json)

## Build the pinned source

The recorded artifact was produced on Linux x86_64 with the fork's upstream
Bazel wrapper and the CI optimization configuration. It was then imported by
the installed November 30 compiler on Apple M1, where the original conversion
reproduction and 128 signed/unsigned lane checks passed. A native macOS Bazel
rebuild has not been tested for byte equivalence.

Start in the DataFrame checkout. Choose an adjacent directory for the Modular
checkout. Read the revision from the pin so updating the dependency requires
changing the reference in one place.

```bash
pin="$PWD/dependencies/mojo-stdlib.json"
fork_checkout="../modular-mojo-stdlib"
repository=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["repository"])' "$pin")
revision=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' "$pin")
git clone --no-checkout "$repository" "$fork_checkout"
git -C "$fork_checkout" checkout --detach "$revision"
(
    cd "$fork_checkout" || exit 1
    build_flags=(
        --config=ci --config=public-cache-readonly
        "--//:modular_version_sha=$revision"
        --remote_cache=grpcs://modular-public.buildbuddy.io
        --remote_upload_local_results=false --remote_executor=
        --remote_downloader= --bes_backend= --bes_results_url=
        --spawn_strategy=sandboxed,standalone
        --strategy=CppCompile=sandboxed,standalone
        --strategy=CppLink=sandboxed,standalone
        --strategy=TestRunner=sandboxed,standalone
        --jobs=2 --local_test_jobs=1
    )
    ./bazelw --batch --nosystem_rc --nohome_rc build "${build_flags[@]}" \
        //Mojo/stdlib/std &&
    ./bazelw --batch --nosystem_rc --nohome_rc test "${build_flags[@]}" \
        --nocache_test_results --test_output=errors \
        //Mojo/stdlib/test/builtin:test_simd.mojo.test \
        //Mojo/stdlib/test/builtin:test_simd_int128_float16.mojo.test
)
```

Bazel writes `bazel-bin/Mojo/stdlib/std/std.mojoc`. These commands select the
tested producer's semantic build settings; build storage locations and resource
supervision are local choices. The DataFrame package builder checks the resulting
bytes against the pinned digest. An independent build with a different digest
needs its own build/test receipt and native compatibility checks before the pin
can be updated; changing the declared digest alone supplies no validation.
Establish the source
revision with a clean checkout and retain the Bazel build/test results with
the output when distributing it. A digest check establishes byte identity.
[Upstream standard-library build and import instructions](https://github.com/modular/modular/blob/b99fef14a316f28977b46f0775deeadd3bb7407b/Mojo/AGENTS.md)

## Build DataFrame and its consumer

From the DataFrame checkout, open the project's locked GPU Pixi shell with
`pixi shell --locked -e gpu`. In that shell, put the Bazel output directory
first and keep the SDK module directory available for the other dependencies.
Mojo uses a comma-separated list for this setting.

```sh
stdlib_directory="$(cd ../modular-mojo-stdlib/bazel-bin/Mojo/stdlib/std && pwd)"
export MODULAR_MOJO_MAX_IMPORT_PATH="$stdlib_directory,$CONDA_PREFIX/lib/mojo"
python3 scripts/build_package.py --provider metal --output dist \
    --stdlib-provenance dependencies/mojo-stdlib.json
mkdir -p build
mojo build -O3 -I dist benchmarks/bench_metal_calibration.mojo -o build/metal-calibration
```

Keep the same standard-library selection when building the application and
calibration executable. The package records the selected artifact, actual
compiler, source and identity settings in `dist/provider.json`. A worker
builder using precompiled DataFrame modules can call `verify_stdlib` with the
product checkout, its real compiler version string, the producer's `stdlib`
record and the pinned JSON path before compiling. Each host's compiler archive
must belong to the project lock. Matching standard-library bytes and settings
preserve the calibration identity across checkout paths.
[Worker verification](../scripts/stdlib_identity.py)

A source-pin build currently requires this explicit selection. The standard
Pixi dependency installation uses the SDK provided by its lock. When upstream
contains the fix, update the pin to the tested upstream revision and its
artifact digest, or use a locked SDK that includes the fix and return to the
ordinary package command. Capture a fresh performance profile whenever the
CPU or Metal build identity changes.
