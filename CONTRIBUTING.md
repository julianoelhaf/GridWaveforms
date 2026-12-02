# Contributing

Start a behavior-changing issue with the affected user, source paper or reader, expected result and guarding test. Record scientific defaults and changes to channel semantics, time reference, valid targets or format compatibility for Julian's approval. Keep the format specification in `contract/`. Routine fixes can link an existing requirement to a regression test.

Use an isolated branch. Exercise the normal entry point with a small fixture, record expected and observed behavior, and update the relevant tutorial or validation row. An actual human reviewer records their own decision. Authorship, co-authorship, contributor credit, review, approval and sign-off are reserved for the people who performed and accepted those roles. This includes commits, issues, reviews, proposed merge text, citations, announcements and acknowledgments. Internal tools receive no credit or generation notice.

## First-time user review

Give a student the [README trial exercise](docs/student-trial/exercise.md). The facilitator keeps a separate [observation and retry sheet](docs/student-trial/observer.md).

## Release

1. Select the source revision, review the exported files and preserve the upstream mapping privately. Keep licensed source notices and scientific dataset credits. Review all history reachable from the public branch or proposed tag. Include only reviewed branches, tags, and assets in a public push.
2. Run `python tools/check_credits.py` and use `--message FILE` to check the proposed squash or release text. Check actual author, committer, issue/MR/PR creator, reviewers, trailers, CFF metadata and generated release notes manually as well. The automated check recognizes common identities and credit lines. A passing check never confers human approval.
3. Run `python -m pytest -q` and `python -m build`. Install the wheel and source archive separately in clean environments. Follow the laptop guide in each. Run the independent reader checks in the validation table and record version, partition, and outcome. Real-data checks use only approved partitions.
4. Check that the wheel, source archive, and software citation identify `gridwaveforms` and agree on the release version. Exercise the public import from the installed wheel. Keep historical study environments pinned and version the on-disk contract independently.
5. For GitHub releases, use a successful Verify run for the exact release commit. Pull-request runs select the PR head and push runs select the pushed commit. Follow the build summary’s download link for `distributions-<commit>-<build-attempt>` and copy the SHA-256 of `SHA256SUMS` from its build summary. From the reviewed checkout on Linux, run `bash tools/distribution_checksums.sh verify DOWNLOADED_DIRECTORY FULL_COMMIT RECEIPT_SHA256`. Every installed-archive job in the [compatibility matrix](docs/validation.md#compatibility-promise) must pass for that bundle. Publish the two verified archives and keep `SOURCE_COMMIT` and `SHA256SUMS` with them. A rebuild needs its own verification.
6. After external user review, Julian publishes the signed-off version, release notes, artifacts, and SHA-256 checksums. Assign an archive DOI after publication and add it to the citation record. For PyPI publication, upload the same two verified archives after the clean public installation and migration check.

## Report a problem

For routine bugs, open a new GitHub issue and select **Bug report**. A small synthetic example helps maintainers reproduce a channel, timing, or label mismatch. Remove utility recordings, private paths and identifying metadata before posting.

For a possible vulnerability or accidental exposure of sensitive data, follow the [security policy](SECURITY.md). For harassment or other conduct concerns, use the private contact in the [code of conduct](CODE_OF_CONDUCT.md).
