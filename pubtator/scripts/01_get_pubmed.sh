#!/usr/bin/env bash
# Make the PubMed annual baseline + daily update files available in data/pubmed_xml/.
#
# Two ways:
#   (a) PUBMED_MIRROR=/path/to/ftp.ncbi.nlm.nih.gov/pubmed bash scripts/01_get_pubmed.sh
#       Links to an existing mirror (read-only use; nothing in the mirror is changed).
#   (b) bash scripts/01_get_pubmed.sh
#       Downloads everything from NCBI (about 72 GB). One connection, as NCBI asks
#       for bulk users; no API key is needed for the bulk files.
# Either way every file is then checked against NCBI's own .md5 file.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
DEST=data/pubmed_xml
mkdir -p "$DEST"
if [ -n "${PUBMED_MIRROR:-}" ]; then
  ln -sfn "$PUBMED_MIRROR/baseline" "$DEST/baseline"
  ln -sfn "$PUBMED_MIRROR/updatefiles" "$DEST/updatefiles"
else
  for d in baseline updatefiles; do
    mkdir -p "$DEST/$d"
    wget --no-verbose --continue --timestamping --recursive --level=1 --no-parent \
         --no-directories --accept 'pubmed*.xml.gz,pubmed*.xml.gz.md5' \
         --directory-prefix "$DEST/$d" "https://ftp.ncbi.nlm.nih.gov/pubmed/$d/"
  done
fi
echo "baseline files: $(ls "$DEST"/baseline/*.xml.gz | wc -l)   update files: $(ls "$DEST"/updatefiles/*.xml.gz | wc -l)"
# md5 check, 32 files at a time
check() { want=$(awk '{print $NF}' "$1.md5"); got=$(md5sum "$1" | cut -d' ' -f1)
          [ "$want" = "$got" ] || echo "MD5 MISMATCH $1"; }
export -f check
ls "$DEST"/baseline/*.xml.gz "$DEST"/updatefiles/*.xml.gz | xargs -P 32 -I{} bash -c 'check {}' | tee logs/pubmed_md5_failures.txt
[ -s logs/pubmed_md5_failures.txt ] && exit 1 || echo "all md5 sums match"
