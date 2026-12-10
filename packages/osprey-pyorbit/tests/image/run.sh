#!/usr/bin/env bash
# Build the osprey-pyorbit test image from the checkout and run pytest in it.
#
#   run.sh [--smoke] [--no-build] [TARGET ...] [-- PYTEST_ARG ...]
#
# With no TARGET the package suite runs. A TARGET inside packages/osprey-pyorbit/
# runs under the package's pytest config, so the framework's conftest never
# loads; any other TARGET (the engine's acceptance suite under tests/) runs
# under the repository's, so tests/conftest.py and the suite's own conftest
# load. Both groups run, and the script fails when either does.
#
# --smoke builds the image and checks that PyORBIT3 and the package import in
# it, without running pytest. --no-build reuses the image already tagged.
#
# Every pytest run first imports `orbit`: a test that skips when PyORBIT3 is
# absent must never skip here, where PyORBIT3 is the reason the image exists.
#
# Environment:
#   OSPREY_PYORBIT_TEST_IMAGE   the image tag (default osprey-pyorbit-test:local)
#   OSPREY_PYORBIT_CACHE_FROM   a buildx --cache-from value, when set
#   OSPREY_PYORBIT_CACHE_TO     a buildx --cache-to value, when set
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
package="packages/osprey-pyorbit"
containerfile="$package/tests/image/Containerfile"
image="${OSPREY_PYORBIT_TEST_IMAGE:-osprey-pyorbit-test:local}"

smoke=0
build=1
targets=()
pytest_args=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --smoke) smoke=1 ;;
        --no-build) build=0 ;;
        --) shift; pytest_args=("$@"); break ;;
        -*) echo "run.sh: unknown option $1 (pytest options go after --)" >&2; exit 2 ;;
        *) targets+=("$1") ;;
    esac
    shift
done
if [ "$smoke" -eq 1 ] && { [ "${#targets[@]}" -gt 0 ] || [ "${#pytest_args[@]}" -gt 0 ]; }; then
    echo "run.sh: --smoke runs no pytest and takes no target" >&2
    exit 2
fi

# The context: every tracked or unignored file that exists in the working
# tree, so an edit not yet committed is what the tests see.
context_tar() {
    git -C "$root" ls-files -z --cached --others --exclude-standard \
        | while IFS= read -r -d '' path; do
            if [ -e "$root/$path" ] || [ -L "$root/$path" ]; then printf '%s\0' "$path"; fi
        done \
        | COPYFILE_DISABLE=1 tar -C "$root" --null -T - -cf -
}

if [ "$build" -eq 1 ]; then
    build_args=(--file "$containerfile" --tag "$image" --load)
    if [ -n "${OSPREY_PYORBIT_CACHE_FROM:-}" ]; then
        build_args+=(--cache-from "$OSPREY_PYORBIT_CACHE_FROM")
    fi
    if [ -n "${OSPREY_PYORBIT_CACHE_TO:-}" ]; then
        build_args+=(--cache-to "$OSPREY_PYORBIT_CACHE_TO")
    fi
    context_tar | docker buildx build "${build_args[@]}" -
fi

if [ "$smoke" -eq 1 ]; then
    exec docker run --rm "$image" python -c '
import importlib.metadata as metadata
import orbit.core
from orbit.core.bunch import Bunch
import osprey_pyorbit
Bunch()
print("PyORBIT", metadata.version("PyORBIT"), "osprey-pyorbit", osprey_pyorbit.__version__)
'
fi

if [ "${#targets[@]}" -eq 0 ]; then
    targets=("$package/tests")
fi
package_targets=()
repo_targets=()
for target in "${targets[@]}"; do
    case "${target#./}" in
        "$package" | "$package"/*) package_targets+=("${target#./}") ;;
        *) repo_targets+=("${target#./}") ;;
    esac
done

# One container runs both groups; the arguments reach it positionally, never
# spliced into the script text.
# shellcheck disable=SC2016 # expanded inside the container
docker run --rm "$image" bash -c '
set -u
python -c "import orbit.core" || { echo "run.sh: PyORBIT3 does not import in the image" >&2; exit 1; }
config=$1; package_count=$2; repo_count=$3; args_count=$4
shift 4
package=("${@:1:package_count}")
repo=("${@:package_count+1:repo_count}")
extra=("${@:package_count+repo_count+1:args_count}")
status=0
if [ "$package_count" -gt 0 ]; then
    python -m pytest -c "$config" "${package[@]}" ${extra[@]+"${extra[@]}"} || status=1
fi
if [ "$repo_count" -gt 0 ]; then
    python -m pytest "${repo[@]}" ${extra[@]+"${extra[@]}"} || status=1
fi
exit "$status"
' run.sh "$package/pyproject.toml" "${#package_targets[@]}" "${#repo_targets[@]}" "${#pytest_args[@]}" \
    ${package_targets[@]+"${package_targets[@]}"} \
    ${repo_targets[@]+"${repo_targets[@]}"} \
    ${pytest_args[@]+"${pytest_args[@]}"}
