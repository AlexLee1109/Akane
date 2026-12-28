#!/bin/bash
# Supply only adopted commits, newest first.
set -euo pipefail
T=$(mktemp -d /private/tmp/f-revert.XXXXXX)
mkdir "$T/before" "$T/after"
git archive HEAD app | tar xf - -C "$T/after"
git archive 2511db3 app | tar xf - -C "$T/before"
git rev-parse HEAD HEAD:app
for commit; do
    git diff "$commit^" "$commit" -- app | (cd "$T/after" && git apply -R -)
    echo "Reversed $commit in scratch"
done
diff -qr "$T/before/app" "$T/after/app"
echo "Application matches $(git rev-parse 2511db3:app)"
