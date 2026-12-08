#!/usr/bin/env bash
# Sets the release version in both pyproject.toml files, commits the change,
# tags the commit with the version and pushes the tag to origin.
set -euo pipefail

RELEASE_VERSION=0.3.0

cd "$(dirname "$0")"

TOML_FILES=(
  "darc-el-backend/pyproject.toml"
  "darc-el-ui/pyproject.toml"
)

if git rev-parse -q --verify "refs/tags/${RELEASE_VERSION}" >/dev/null; then
  echo "Tag ${RELEASE_VERSION} already exists." >&2
  exit 1
fi

for file in "${TOML_FILES[@]}"; do
  # Only replace the first top-level 'version = "..."' line (the [project] version)
  sed -i "0,/^version = \".*\"/s//version = \"${RELEASE_VERSION}\"/" "$file"
  echo "Set version ${RELEASE_VERSION} in ${file}"
done

git add "${TOML_FILES[@]}" perform_release.sh
git commit -m "new version ${RELEASE_VERSION}"
git tag "${RELEASE_VERSION}"
git push origin HEAD
git push origin "${RELEASE_VERSION}"

echo "Release ${RELEASE_VERSION} tagged and pushed."
