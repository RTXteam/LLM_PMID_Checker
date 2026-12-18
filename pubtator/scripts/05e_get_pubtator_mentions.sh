#!/usr/bin/env bash
# PubTator 3 entity annotations: PMID, type, concept id, the exact words tagged, resource.
# The current release is used; the KGX was built from the release of 2026-03-17.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
mkdir -p data/pubtator_mentions
for t in chemical disease gene; do
  wget --no-verbose --timestamping --directory-prefix data/pubtator_mentions "https://ftp.ncbi.nlm.nih.gov/pub/lu/PubTator3/${t}2pubtator3.gz"
done
ls -la data/pubtator_mentions
