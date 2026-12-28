# Essentia / MTG model weights

The `.pb` TensorFlow weights this project uses for music analysis are **not**
stored in this repository. Fetch them with:

```bash
scripts/fetch_essentia_models.sh          # into ./models
```

## Why they are not committed

They are distributed by the Music Technology Group (UPF) under
**CC BY-NC-SA 4.0** — non-commercial, share-alike. This repository is MIT, and
MIT cannot relicense NC/SA content, so redistributing the weights here would
make a licence claim the repository cannot support. Downloading them from the
original publisher keeps both licences intact.

Applies to:

- `discogs-effnet-bs64-1.pb` (embedding model, ~18 MB)
- `genre_discogs400-discogs-effnet-1.pb`
- `mood_acoustic-discogs-effnet-1.pb`
- `voice_instrumental-discogs-effnet-1.pb`

Source: <https://essentia.upf.edu/models.html>

> "All the models created by the MTG are licensed under CC BY-NC-SA 4.0 and are
> also available under proprietary license upon request."

## The `.json` sidecars

The small `.json` files kept alongside this README are the per-model label
taxonomies and layer names that `scripts/Essentia_music_analysis/` reads at
runtime. They come from the same MTG distribution and carry the same
CC BY-NC-SA 4.0 terms; they are kept in-tree only because the code needs them
before any network access happens.

If you use these models in research, cite:

```bibtex
@inproceedings{alonso2020tensorflow,
  title={Tensorflow Audio Models in {Essentia}},
  author={Alonso-Jim{\'e}nez, Pablo and Bogdanov, Dmitry and Pons, Jordi and Serra, Xavier},
  booktitle={International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year={2020}
}
```
