# PeopleGator release workflow

`develop` is the integration branch and the target for implementation PRs, including release preparation. `main` represents released code. A release promotion PR goes from `develop` to `main`. Authorization to prepare a release does not authorize promotion or publication.

## Prepare the release

1. Complete and merge into `develop` all issues intended for the release.
2. Create a dedicated release preparation issue with the agreed version and scope. Use [Semantic Versioning](https://semver.org/) and the compatibility of the included changes to choose a MAJOR, MINOR or PATCH increment. Record the approved version in the issue before starting preparation.
3. Create `release/<version>` from the latest `origin/develop`. Use the [temporary clone workflow](AGENT_TEMP_CLONES.md) when preparing the release with Codex CLI.
4. Update `[project].version` in [pyproject.toml](../pyproject.toml), the sole manually maintained application version. PeopleGator reads its runtime version from the installed `people-gator` distribution metadata. Refresh that metadata as needed, including reinstalling an editable installation after changing the version. Prepare release notes and update the documentation affected by the release. Run the relevant existing tests and build the source distribution and wheel using the [testing guide](TESTING.md#how-to-run-tests). Verify that the declared, built, installed and runtime versions agree.
5. Open a release preparation PR from `release/<version>` to `develop`. Use the [PR template](../.github/pull_request_template.md) and follow the [development workflow](../AGENTS.md#github-development-workflow) for acceptance criteria, validation and human review. Obtain explicit authorization before merging the reviewed PR into `develop`.

## Promote and publish

1. Once release preparation has merged, open a separate PR from `develop` to `main`. Review the exact changes the PR would publish against the agreed release scope. If it contains changes outside that scope, resolve the scope discrepancy before merging. Obtain explicit authorization before merging the reviewed promotion PR.
2. After the promotion succeeds and publication is authorized, identify the commit on `main` produced by the promotion. Create and push the Git tag `v<version>` pointing to that commit.
3. Create a GitHub Release from the pushed tag and include the prepared release notes. The declared and installed package versions must match the published version and the version component of `v<version>`.
