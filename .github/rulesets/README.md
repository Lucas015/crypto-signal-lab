# Branch rulesets

`development.json` is importable. In the repository: **Settings**, then **Rules**, then
**Rulesets**, then **New ruleset**, then **Import a ruleset**, and pick the file.

It is committed rather than only configured, so the branch policy is reviewable in a diff
like everything else, and recoverable if someone changes it in the UI by accident.

## Who it applies to

Repository admins can bypass it, so the owner can still push straight to `development` for a
one-line fix. Everyone else, including collaborators with write access, is held to the pull
request flow.

That is a deliberate trade of safety for convenience, and worth revisiting if the project
ever gains a second maintainer. The stricter alternatives, in order:

- `"bypass_mode": "pull_request"` still forces a pull request but lets the admin merge
  without waiting on the review requirement.
- `"bypass_actors": []` applies every rule to everyone, owner included.

## What it does

- **No direct pushes to `development`** for anyone without the admin role.
- **No force pushes and no deleting the branch.**
- **All nine CI checks must pass**, and the branch has to be up to date with
  `development` first. Those nine names are checked against `ci.yml` by a test, so a
  renamed job cannot silently leave a gate unguarded.
- **Review threads must be resolved** before merging.

## Why zero required approvals

GitHub will not let you approve your own pull request. On a repository with one person
holding write access, requiring an approval is a deadlock: nothing can ever be merged
without adding yourself to the bypass list, which defeats the point of the ruleset.

Zero approvals still gets you what matters from a collaborator: nothing of theirs reaches
`development` without a pull request, and CI has to be green before you merge it.

When someone else has write access, raise `required_approving_review_count` to 1 and set
`require_code_owner_review` to `true`. `CODEOWNERS` already requests your review on every
pull request, so that combination means nothing merges without you having looked at it.

One detail to check after importing: `actor_id: 5` is the repository admin role. Role IDs
are positional rather than documented in the ruleset schema, so confirm the bypass list in
the UI reads "Repository admin" once the import lands, rather than some other role.

## If the import is rejected

GitHub's ruleset schema changes from time to time and this file has not been round-tripped
through an actual import. If it complains, create the ruleset by hand with the settings
above, then **export** it from the UI and replace this file with what GitHub produced. That
gives a version known to match whatever schema is current.
