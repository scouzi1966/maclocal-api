#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK_ROOT="$ROOT_DIR/.build/release-tooling-tests"
rm -rf "$WORK_ROOT"
mkdir -p "$WORK_ROOT"

echo "[release-tooling-test] dependency policy"
uv run --locked --python 3.9 --extra dev python Scripts/tests/test_dependency_lock.py -v
uv run --locked --python 3.12 --extra dev python Scripts/tests/test_dependency_lock.py -v

echo "[release-tooling-test] SwiftPM wrapper helpers"
python3 "$ROOT_DIR/Scripts/tests/test_swiftpm_package_name.py" -v
python3 "$ROOT_DIR/Scripts/tests/test_afmkit_source_fingerprint.py" -v
python3 "$ROOT_DIR/Scripts/tests/test_swiftpm_skip_build.py" -v

fail() {
  echo "[release-tooling-test] $*" >&2
  exit 1
}

"$ROOT_DIR/Scripts/check-afmkit-consumer-boundary.sh"
"$ROOT_DIR/Scripts/tests/test-foundation-build-gate.sh"

echo "[release-tooling-test] Swift Tree-sitter revision in both dependency graphs"
"$ROOT_DIR/Scripts/check-tree-sitter-highlighting.sh"
fixture="$WORK_ROOT/tree-sitter"
mkdir -p "$fixture/Scripts" "$fixture/Tests/TUIHarness"
cp "$ROOT_DIR/Scripts/check-tree-sitter-highlighting.sh" "$fixture/Scripts/"
ln -s "$ROOT_DIR/Sources" "$fixture/Sources"
for file in Package.swift Package.resolved Tests/TUIHarness/Package.resolved; do
  cp "$ROOT_DIR/$file" "$fixture/$file"
done
"$fixture/Scripts/check-tree-sitter-highlighting.sh"
for file in Package.swift Package.resolved Tests/TUIHarness/Package.resolved; do
  sed 's/08ef81eb8620617b55b08868126707ad72bf754f/0000000000000000000000000000000000000000/g' \
    "$ROOT_DIR/$file" > "$fixture/$file"
  if "$fixture/Scripts/check-tree-sitter-highlighting.sh" > "$fixture/failure.log" 2>&1; then
    fail "Tree-sitter accepted a changed revision in $file"
  fi
  grep -Fq "in $file" "$fixture/failure.log" || fail "unexpected Tree-sitter failure for $file"
  cp "$ROOT_DIR/$file" "$fixture/$file"
done

codeql_workflow="$ROOT_DIR/.github/workflows/codeql-analysis.yml"
if grep -Eq 'AFMKIT_READ_TOKEN|private-dependency-notice|while AFMKit is private' "$codeql_workflow"; then
  fail "CodeQL still treats the public AFMKit release as a private dependency"
fi
grep -Fq 'Scripts/resolve-release-dependencies.sh' "$codeql_workflow" || \
  fail "CodeQL does not resolve the tracked public release graph"

mkdir -p "$WORK_ROOT/nested/AFMKit_AFMKitMLX.bundle/Contents/Resources"
printf 'fixture' > "$WORK_ROOT/nested/AFMKit_AFMKitMLX.bundle/Contents/Resources/default.metallib"
resolved="$($ROOT_DIR/Scripts/resolve-afmkit-resource.sh --metallib "$WORK_ROOT/nested")"
[[ "$resolved" == */Contents/Resources/default.metallib ]] || \
  fail "nested Xcode 27 metallib was not resolved"

fake_git="$WORK_ROOT/git-denied"
cat > "$fake_git" <<'SH'
#!/usr/bin/env bash
exit 128
SH
chmod 700 "$fake_git"
auth_log="$WORK_ROOT/auth-error.log"
if AFMKIT_GIT_COMMAND="$fake_git" \
   AFMKIT_READ_TOKEN="must-not-appear" \
   "$ROOT_DIR/Scripts/resolve-release-dependencies.sh" --check-access \
   >"$auth_log" 2>&1; then
  fail "unauthenticated AFMKit access unexpectedly succeeded"
fi
grep -Fq 'Cannot read the exact provider dependency' "$auth_log" || \
  fail "AFMKit access error is not actionable"
grep -Fq 'AFMKIT_READ_TOKEN' "$auth_log" || \
  fail "private AFMKit error does not name the CI secret"
if grep -Fq 'must-not-appear' "$auth_log"; then
  fail "private AFMKit token leaked into diagnostics"
fi

expected_afmkit_revision="$(python3 - "$ROOT_DIR/Package.resolved" <<'PY'
import json
import sys

lock = json.load(open(sys.argv[1]))
pin = next(pin for pin in lock["pins"] if pin["identity"] == "afmkit")
print(pin["state"]["revision"])
PY
)"
expected_afmkit_version="$(python3 - "$ROOT_DIR/Package.resolved" <<'PY'
import json
import sys

lock = json.load(open(sys.argv[1]))
pin = next(pin for pin in lock["pins"] if pin["identity"] == "afmkit")
print(pin["state"].get("version", ""))
PY
)"
fake_public_git="$WORK_ROOT/git-public"
cat > "$fake_public_git" <<'SH'
#!/usr/bin/env bash
arguments=" $* "
if [[ -z "$EXPECTED_AFMKIT_VERSION" ]]; then
  [[ "$arguments" == *" fetch "* && "$arguments" == *" $EXPECTED_AFMKIT_REVISION " ]] || exit 2
  exit 0
fi
for ref in \
  "refs/tags/$EXPECTED_AFMKIT_VERSION" \
  "refs/tags/$EXPECTED_AFMKIT_VERSION^{}" \
  "refs/tags/v$EXPECTED_AFMKIT_VERSION" \
  "refs/tags/v$EXPECTED_AFMKIT_VERSION^{}"; do
  [[ "$arguments" == *" $ref "* ]] || exit 2
done
printf '%s\t%s\n' "$EXPECTED_AFMKIT_REVISION" "refs/tags/v$EXPECTED_AFMKIT_VERSION^{}"
SH
chmod 700 "$fake_public_git"
if ! EXPECTED_AFMKIT_REVISION="$expected_afmkit_revision" \
   EXPECTED_AFMKIT_VERSION="$expected_afmkit_version" \
   AFMKIT_GIT_COMMAND="$fake_public_git" \
   "$ROOT_DIR/Scripts/resolve-release-dependencies.sh" --check-access \
   >"$WORK_ROOT/public-access.log" 2>&1; then
  fail "the locked public AFMKit dependency was not recognized"
fi

if grep -Fq '.github/workflows' "$ROOT_DIR/Scripts/check-afmkit-consumer-boundary.sh" || \
   grep -Fq 'AFMKIT_READ_TOKEN' "$ROOT_DIR/Scripts/check-afmkit-consumer-boundary.sh"; then
  fail "local consumer boundary still depends on hosted workflow configuration"
fi

public_gate_log="$WORK_ROOT/public-release-error.log"
if (
  export AFMKIT_READ_TOKEN="public-gate-secret"
  source "$ROOT_DIR/Scripts/check-public-release-eligibility.sh"
  read_public_release_sources() {
    echo $'afmkit\thttps://github.com/scouzi1966/AFMKit.git\t1111111111111111111111111111111111111111\t0.1.18-rc.4'
  }
  probe_public_source() {
    return 1
  }
  check_public_release_eligibility
) >"$public_gate_log" 2>&1; then
  fail "production public-release gate accepted a private dependency"
fi
grep -Fq 'is not anonymously fetchable' "$public_gate_log" || \
  fail "public-release failure is not actionable"
if grep -Fq 'public-gate-secret' "$public_gate_log"; then
  fail "public-release gate leaked a development token"
fi

if [[ -z "$expected_afmkit_version" ]]; then
  if AFM_RELEASE_MODE=1 "$ROOT_DIR/Scripts/check-afmkit-consumer-boundary.sh" >"$WORK_ROOT/development-release.log" 2>&1; then
    fail "release mode accepted a development revision"
  fi
  grep -Fq 'release builds require a versioned AFMKit dependency' "$WORK_ROOT/development-release.log" || \
    fail "unexpected release-mode failure for a development revision"
  if "$ROOT_DIR/Scripts/check-public-release-eligibility.sh" >"$WORK_ROOT/development-public.log" 2>&1; then
    fail "a development revision was publishable"
  fi
  grep -Fq 'must use an exact semantic version' "$WORK_ROOT/development-public.log" || \
    fail "public eligibility failed for the wrong reason"
else
  release_source="$(
    source "$ROOT_DIR/Scripts/check-public-release-eligibility.sh"
    read_public_release_sources
  )"
  IFS=$'\t' read -r release_identity release_url release_revision release_version <<<"$release_source"
  [[ "$release_identity" == "afmkit" ]] || fail "release source identity is not AFMKit"
  [[ "$release_url" == "https://github.com/scouzi1966/AFMKit.git" ]] || \
    fail "release source is not the canonical public HTTPS repository"
  [[ "$release_revision" =~ ^[0-9a-f]{40}$ ]] || fail "release lock revision is not immutable"
  [[ "$release_version" == "$expected_afmkit_version" ]] || fail "release version differs from the tracked AFMKit lock"
  grep -Fq "exact: \"$release_version\"" "$ROOT_DIR/Package.swift" || \
    fail "release manifest is not pinned to the locked AFMKit version"
fi

private_gate_log="$WORK_ROOT/private-version-error.log"
if (
  export AFMKIT_READ_TOKEN="private-gate-secret"
  source "$ROOT_DIR/Scripts/check-public-release-eligibility.sh"
  read_public_release_sources() {
    echo $'afmkit\thttps://github.com/scouzi1966/AFMKit.git\t1111111111111111111111111111111111111111\t0.1.18-rc.4'
  }
  probe_public_source() {
    [[ -z "${AFMKIT_READ_TOKEN:-}" ]]
  }
  check_public_release_eligibility
) >"$private_gate_log" 2>&1; then
  fail "production public-release gate accepted an authenticated-only exact dependency"
fi
grep -Fq 'is not anonymously fetchable' "$private_gate_log" || \
  fail "public-release gate did not reject the authenticated-only exact dependency"
if grep -Fq 'private-gate-secret' "$private_gate_log"; then
  fail "public-release gate leaked a development token"
fi

if ! (
  export AFMKIT_READ_TOKEN="public-gate-secret"
  source "$ROOT_DIR/Scripts/check-public-release-eligibility.sh"
  read_public_release_sources() {
    echo $'afmkit\thttps://github.com/scouzi1966/AFMKit.git\t1111111111111111111111111111111111111111\t0.1.18-rc.4'
  }
  probe_public_source() {
    return 0
  }
  check_public_release_eligibility
) >"$WORK_ROOT/public-release-success.log" 2>&1; then
  fail "production public-release gate rejected an anonymous exact dependency"
fi

prefix="$WORK_ROOT/custom-prefix"
mkdir -p \
  "$prefix/bin/MacLocalAPI_AFMKit.bundle" \
  "$prefix/bin/MacLocalAPI_AFMEvaluationHost.bundle" \
  "$prefix/bin/AFMKit_AFMKitMLX.bundle" \
  "$prefix/bin/AFMKit_AFMKitDwarfStar.bundle" \
  "$prefix/libexec/afm/MacLocalAPI_AFMKit.bundle/Evals" \
  "$prefix/libexec/afm/MacLocalAPI_AFMEvaluationHost.bundle/Evals" \
  "$prefix/libexec/afm/AFMKit_AFMKitMLX.bundle/Contents/Resources" \
  "$prefix/libexec/afm/AFMKit_AFMKitDwarfStar.bundle/metal" \
  "$prefix/share/afm"
printf 'binary' > "$prefix/bin/afm"
printf 'unrelated' > "$prefix/bin/keep-me"
printf 'unrelated' > "$prefix/libexec/afm/keep-me"
printf 'unrelated' > "$prefix/share/afm/keep-me"
mkdir -p "$prefix/share/afm/webui"
printf '<html></html>' > "$prefix/share/afm/webui/index.html"
printf 'unrelated' > "$prefix/share/afm/webui/keep-me"
INSTALL_PREFIX="$prefix" "$ROOT_DIR/Scripts/uninstall.sh"
[[ ! -e "$prefix/bin/afm" ]] || fail "custom-prefix binary was not removed"
[[ ! -e "$prefix/bin/MacLocalAPI_AFMKit.bundle" ]] || fail "legacy evaluation bundle was not removed"
[[ ! -e "$prefix/libexec/afm/MacLocalAPI_AFMKit.bundle" ]] || fail "legacy libexec evaluation bundle was not removed"
[[ ! -e "$prefix/bin/MacLocalAPI_AFMEvaluationHost.bundle" ]] || fail "evaluation bundle was not removed"
[[ ! -e "$prefix/libexec/afm/MacLocalAPI_AFMEvaluationHost.bundle" ]] || fail "libexec evaluation bundle was not removed"
[[ ! -e "$prefix/bin/AFMKit_AFMKitMLX.bundle" ]] || fail "custom-prefix bundle was not removed"
[[ ! -e "$prefix/libexec/afm/AFMKit_AFMKitDwarfStar.bundle" ]] || fail "libexec bundle was not removed"
[[ ! -e "$prefix/share/afm/webui" ]] || fail "WebUI was not removed"
[[ -f "$prefix/bin/keep-me" ]] || fail "uninstall deleted an unrelated bin file"
[[ -f "$prefix/libexec/afm/keep-me" ]] || fail "uninstall deleted an unrelated libexec file"
[[ -f "$prefix/share/afm/keep-me" ]] || fail "uninstall deleted an unrelated share/afm file"

for workflow in "$ROOT_DIR/.github/workflows/release.yml" "$ROOT_DIR/.github/workflows/nightly.yml"; do
  grep -Fq "node-version: '24'" "$workflow" || \
    fail "$(basename "$workflow") does not use Node.js 24 for the WebUI"
  grep -Fq 'cp -R Resources/webui/. release-package/Resources/webui/' "$workflow" || \
    fail "$(basename "$workflow") does not recursively stage the WebUI"
  grep -Fq 'Scripts/verify-webui.sh release-package/Resources/webui' "$workflow" || \
    fail "$(basename "$workflow") does not verify the staged WebUI directory"
  if grep -Fq 'Resources/webui/index.html.gz' "$workflow"; then
    fail "$(basename "$workflow") still references the removed single-file WebUI payload"
  fi
done

grep -Fq 'rm -rf "$REPO_ROOT/build"' "$ROOT_DIR/Scripts/build-nightly-wheel.sh" || \
  fail "nightly wheel builds do not remove stale setuptools build output"

mkdir -p "$WORK_ROOT/old-node"
printf '#!/bin/sh\necho 20.19.0\n' > "$WORK_ROOT/old-node/node"
printf '#!/bin/sh\nexit 1\n' > "$WORK_ROOT/old-node/npm"
chmod +x "$WORK_ROOT/old-node/"*
if PATH="$WORK_ROOT/old-node:$PATH" "$ROOT_DIR/Scripts/build-webui.sh" >"$WORK_ROOT/node.log" 2>&1; then
  fail "WebUI build accepted Node.js 20"
fi
grep -Fq 'Node.js 20.19.0 is unsupported' "$WORK_ROOT/node.log" || fail "Missing Node.js upgrade hint"

webui="$WORK_ROOT/split-webui"
immutable="$webui/_app/immutable"
mkdir -p "$immutable"/{entry,chunks,assets}
for name in _app/version.json build.json manifest.webmanifest config.json sw.js; do
  printf '{}' > "$webui/$name"
done
mkdir -p "$webui/recommended-mcp"
printf 'icon' > "$webui/recommended-mcp/test.ico"
printf '{path:"%s"}\n' config.json sw.js recommended-mcp/test.ico > "$webui/service-worker.js"
printf '<html>' > "$webui/index.html"
for name in entry/start entry/app entry/payload chunks/lazy; do
  printf 'export {}' > "$immutable/$name.hash.js"
  printf '{path:"_app/immutable/%s.hash.js"}\n' "$name" >> "$webui/service-worker.js"
done
grep '/entry/' "$webui/service-worker.js" >> "$webui/index.html"
printf '</html>' >> "$webui/index.html"
printf 'body{}' > "$immutable/assets/app.hash.css"
printf '{path:"_app/immutable/assets/app.hash.css"}' >> "$webui/service-worker.js"
"$ROOT_DIR/Scripts/verify-webui.sh" "$webui"

mv "$webui/recommended-mcp/test.ico" "$WORK_ROOT/test.ico"
if "$ROOT_DIR/Scripts/verify-webui.sh" "$webui" >"$WORK_ROOT/icon.log" 2>&1; then
  fail "WebUI verifier accepted a missing static asset"
fi
grep -Fq 'test.ico' "$WORK_ROOT/icon.log" || fail "Expected missing static asset error"
mv "$WORK_ROOT/test.ico" "$webui/recommended-mcp/test.ico"
cp "$immutable/entry/app.hash.js" "$immutable/entry/app.stale.js"
if "$ROOT_DIR/Scripts/verify-webui.sh" "$webui" >"$WORK_ROOT/stale-webui.log" 2>&1; then
  fail "WebUI verifier accepted a stale entry point"
fi
grep -Fq 'app.stale.js' "$WORK_ROOT/stale-webui.log" || fail "Expected stale WebUI entry error"
rm "$immutable/entry/app.stale.js" "$immutable/chunks/lazy.hash.js"
if "$ROOT_DIR/Scripts/verify-webui.sh" "$webui" >"$WORK_ROOT/partial-webui.log" 2>&1; then
  fail "WebUI verifier accepted a missing lazy chunk"
fi
grep -Fq 'lazy.hash.js' "$WORK_ROOT/partial-webui.log" || fail "Expected missing WebUI chunk error"

for project in "$ROOT_DIR/pyproject.toml" "$ROOT_DIR/pyproject-next.toml"; do
  grep -Fq '"bin/*/*/*/*/*"' "$project" || \
    fail "$(basename "$project") does not include nested Xcode 27 bundle resources"
  grep -Fq '"share/webui/**/*"' "$project" || \
    fail "$(basename "$project") does not include the nested WebUI asset tree"
done

echo "[release-tooling-test] release lock, authentication boundaries, nested resources, and uninstall verified"
