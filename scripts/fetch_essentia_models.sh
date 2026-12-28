#!/usr/bin/env bash
# Fetch the Essentia/MTG models used by scripts/Essentia_music_analysis.
#
# These weights are licensed CC BY-NC-SA 4.0 (non-commercial, share-alike) and
# are therefore NOT redistributed in this repository, which is MIT. Fetch them
# locally before running the Essentia stage:
#
#     scripts/fetch_essentia_models.sh            # into ./models
#     scripts/fetch_essentia_models.sh /path/dir  # into another directory
#
# Skip-if-present, so re-running is cheap.
set -euo pipefail

DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/models}"
BASE="https://essentia.upf.edu/models"

fetch() {
    local rel="$1" out="$DEST/$(basename "$1")"
    if [ -s "$out" ]; then
        echo "present: $(basename "$rel")"
    else
        echo "fetching: $(basename "$rel")"
        curl -fSL --retry 3 --progress-bar "$BASE/$rel" -o "$out"
    fi
}

mkdir -p "$DEST"

# Embedding model
fetch feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb
fetch feature-extractors/discogs-effnet/discogs-effnet-bs64-1.json

# Classification heads
fetch classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.pb
fetch classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json
fetch classification-heads/mood_acoustic/mood_acoustic-discogs-effnet-1.pb
fetch classification-heads/mood_acoustic/mood_acoustic-discogs-effnet-1.json
fetch classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.pb
fetch classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.json

echo
echo "Models ready in: $DEST"
echo "Licence: CC BY-NC-SA 4.0 — non-commercial. See $BASE and cite"
echo "Alonso-Jimenez et al., 'Tensorflow Audio Models in Essentia' (ICASSP 2020)."
