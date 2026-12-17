#!/usr/bin/env bash
# Official synonym sources for the two vocabularies PubTator normalizes to:
# MeSH entry terms (chemicals, diseases) and NCBI Gene symbols/aliases.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
mkdir -p data/vocab
for f in desc2026.xml supp2026.xml; do
  wget --no-verbose --timestamping --directory-prefix data/vocab "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/$f"
done
wget --no-verbose --timestamping --directory-prefix data/vocab "https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene_info.gz"
ls -la data/vocab
