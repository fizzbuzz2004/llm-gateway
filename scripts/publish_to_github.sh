#!/usr/bin/env bash
# Publish this repository to GitHub as a private repo.
#
# Prerequisite: `gh auth login` has been completed on this machine.
#
# Usage:
#   ./scripts/publish_to_github.sh              # uses repo name "llm-gateway"
#   ./scripts/publish_to_github.sh my-repo-name
#
# Safe to re-run: it refuses to overwrite an existing remote, and it only pushes
# when the local tree is clean.

set -euo pipefail

REPO_NAME="${1:-llm-gateway}"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
fail() { printf '\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }

say "1/5 Checking GitHub authentication"
if ! gh auth status >/dev/null 2>&1; then
  fail "Not logged in. Run: gh auth login --hostname github.com --git-protocol https --web"
fi
gh auth status

say "2/5 Checking working tree is clean"
if [ -n "$(git status --porcelain)" ]; then
  fail "Uncommitted changes present. Commit or stash them first:
  git add -A && git commit -m 'your message'"
fi
echo "Clean on branch '$BRANCH'."

say "3/5 Checking for secrets that must never be committed"
blocked=0
for pattern in '.env' '*.pem' '*.key'; do
  while IFS= read -r tracked; do
    [ -z "$tracked" ] && continue
    case "$tracked" in
      *.env.example) continue ;;
    esac
    printf '  refusing to publish: %s\n' "$tracked"
    blocked=1
  done < <(git ls-files "$pattern")
done
[ "$blocked" -eq 0 ] || fail "Remove the files above from git tracking first."
echo "No secret files tracked."

say "4/5 Creating the remote repository (private)"
if git remote get-url origin >/dev/null 2>&1; then
  echo "Remote 'origin' already exists: $(git remote get-url origin)"
  echo "Pushing to it instead of creating a new repo."
else
  if gh repo view "$REPO_NAME" >/dev/null 2>&1; then
    fail "A repo named '$REPO_NAME' already exists on your account. Pass a different name."
  fi
  gh repo create "$REPO_NAME" \
    --private \
    --source=. \
    --remote=origin \
    --description "Enterprise LLM gateway: multi-tenant auth, PII redaction, budgets, streaming, audit logs" \
    --disable-wiki
fi

say "5/5 Pushing '$BRANCH'"
git push --set-upstream origin "$BRANCH"

say "Done"
gh repo view --json nameWithOwner,url,visibility \
  --jq '"repo:        \(.nameWithOwner)\nvisibility:  \(.visibility)\nurl:         \(.url)"'
