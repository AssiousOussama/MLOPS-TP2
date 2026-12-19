#!/usr/bin/env bash
# Isolate the cache, remote and CSV from the developer's checkout.
set -euo pipefail
export DVC_NO_ANALYTICS=1
sandbox=$(mktemp -d)
export DVC_SITE_CACHE_DIR="$sandbox/site-cache"
trap 'rm -rf "$sandbox"' EXIT
git clone --quiet --no-local . "$sandbox/project"
cd "$sandbox/project"
dvc remote modify --local local_remote url "$sandbox/storage"
python src/generate_data.py v2
dvc commit data/raw/churn.csv.dvc
git diff --ignore-cr-at-eol --exit-code -- data/raw/churn.csv.dvc
dvc push data/raw/churn.csv.dvc
mv data/raw/churn.csv "$sandbox/reference.csv"
dvc cache dir --local "$sandbox/empty-cache"
dvc pull data/raw/churn.csv.dvc
cmp "$sandbox/reference.csv" data/raw/churn.csv
