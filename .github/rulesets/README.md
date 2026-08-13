# Branch rulesets

`development.json` is importable. In the repository: **Settings**, then **Rules**, then
**Rulesets**, then **New ruleset**, then **Import a ruleset**, and pick the file.

It is committed rather than only configured, so the branch policy is reviewable in a diff
like everything else, and recoverable if someone changes it in the UI by accident.

## What it does

- **No direct pushes to `development`.** Every change arrives as a pull request.
- **No force pushes and no deleting the branch.**
- **All nine CI checks must pass**, and the branch has to be up to date with
  `development` first. Those nine names are checked against `ci.yml` by a test, so a
  renamed job cannot silently leave a gate unguarded.
- **Review threads must be resolved** before merging.

## Why zero required approvals

GitHub will not let you approve your own pull request. On a repository with one person
holding write access, requiring an approval is a deadlock: nothing can ever be merged
without adding yourself to the bypass list, which defeats the point of the ruleset.

Zero approvals still gets you what matters. Nothing reaches `development` without a pull
request, CI has to be green, and merging is a deliberate act you take after reading the
diff. The rules apply to you as well, since `bypass_actors` is empty.

When someone else has write access, raise `required_approving_review_count` to 1 and set
`require_code_owner_review` to `true`. `CODEOWNERS` already requests your review on every
pull request, so that combination means nothing merges without you having looked at it.

## If the import is rejected

GitHub's ruleset schema changes from time to time and this file has not been round-tripped
through an actual import. If it complains, create the ruleset by hand with the settings
above, then **export** it from the UI and replace this file with what GitHub produced. That
gives a version known to match whatever schema is current.
