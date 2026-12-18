# Workbench project instructions

After making code changes, run `tox -e lint` from the repository root before finishing. Review any formatting changes and fix lint failures introduced by your changes.

For CDK diffs, always use the target account’s admin AWS_PROFILE and matching admin WORKBENCH_CONFIG. For example, use `AWS_PROFILE=idb-dev-admin` with `WORKBENCH_CONFIG=~/.workbench/ideaya_dev_admin.json`. Verify both point to the intended environment before running `cdk diff`.
