# AI Analysis Guide — audioset_tagging_cnn output folder

**Version:** 3.4.0

Created by the `audioset_tagging_cnn` inference script; this guide is copied into each output folder beside the artifacts.

---

## What is in the folder

| File                                               | What it is                                                         | Use it?                                       |
| -------------------------------------------------- | ------------------------------------------------------------------ | --------------------------------------------- |
| `summary_events.csv`                               | Timestamped blocks for classes peaking ≥ 0.02 (top 3 blocks per class). | **Read first.**                               |
| `detailed_events_delta_ai_attention_friendly.json` | Per-class events (no 3-cap) + attack/decay traces, RLE-compressed. | Every occurrence of one class; metaphor test. |
| `full_event_log.h5`                                | Raw probability matrix, `(frames × 527)` classes.                  | Source file.                  |
| `interactive_dashboard.html`                       | Self-contained Plotly view of all 527 classes.                     | Visual, for User.                              |
| `eventogram.png`                                   | Static picture: spectrogram + the top-10 loudest classes.          | Visual gloss only.                            |
| `auditory_cognition_guide_template.md`             | This file.                                                         | —                                             |

The `.h5` is the complete forensic record: `framewise_output`, `labels`, `timestamps`, `stft_viz`, plus an `effective_ui_fps` attribute.

---


## Summary mode — "Timeline of confident events" (peak ≥ 0.30)

**Read this before the recipe:**

- **Only the top 3 blocks per class are in the CSV.** A class showing 3 rows may have had 30. Never read row count as an occurrence count, and never compare classes by row count. (Full detail: *Five facts* #3.)
- **The CSV's gate is per class, not per row.** A class is listed if its file-wide peak reaches 0.02; its blocks may peak lower (they form at 0.01). A class whose overall peak stays below 0.02 never appears.
- **The ≥ 0.30 summary is a high-confidence slice, not "the events".** It is usually a small minority of the CSV, and on music- or bed-dominated audio it can collapse to a handful of rows. That is the filter working, not an empty file — if it happens, go to *Forensic mode* or *Tracking a bed class over time*, not to a lower threshold.

**Input:** `summary_events.csv`. Columns:

```
sound_class, start_time_seconds, end_time_seconds, duration_seconds, peak_probability, average_probability
```

**Recipe (no code):**

1. Read the CSV.
2. Keep every row with `peak_probability >= 0.30`.
3. Format each as `mm:ss–mm:ss  <sound_class>  peak=0.xx`.
4. Sort by `start_time_seconds`.

`0.30` is the working "confident" line for `Cnn14_DecisionLevelMax`. Call the result a *0.30 summary* — do not present it as "the events".

Then add one or two lines of interpretation (phases, likely on-screen cause), and state the **baseline texture** first: the class with the longest `duration_seconds` rows spread across the file is the bed (e.g. "Speech" spanning minutes ⇒ talk-heavy, everything else is background). A row's `average_probability` near its peak = a sustained sound; far below = a spike.

**If the 0.30 summary is too sparse** — only a few rows, or the important change is a background class getting stronger/weaker rather than a separate event — do not stop here; the answer is in *Forensic mode* (all CSV classes) or *Tracking a bed class over time* (HDF5).

Real example: on a 4-minute song the 0.30 summary kept **3 of 83 rows** (a full-length Music bed, one 3 s blip, one Singing block at 0.33) and could not show the instrumental break. A 10 s mean of `Singing` from the HDF5 showed the sung sections and the dropout clearly, even though its per-frame values hovered around 0.11 — well below 0.30.

---

## Forensic mode — read the whole CSV, clustered (minimal coding is fine)

The CSV is **unfiltered**: every class whose peak reaches 0.02. Row count is a property of the audio, not of the threshold: dense scenes produce hundreds of rows, a quiet talk recording far fewer. Count your own rows before reasoning about proportions — a ≥0.30 summary is typically a small minority, but the fraction is not a constant. The rows you drop are not filler — rare and low-signal events live there, and the *supporting* members of a sound family are almost always below 0.30 (e.g. "Explosion" faint, and the "Boom / Burst / Gunshot" that co-fire with it fainter still).

A plain read fails at this length: hundreds of rows is too long to eyeball, and the file is sorted by start time, so one physical event is scattered across several near-identical rows. **Cluster by time instead** — stdlib only:

```python
import csv, collections
rows = list(csv.DictReader(open('summary_events.csv')))
BUCKET = 10                                  # seconds
scenes = collections.defaultdict(list)
for r in rows:
    t = int(float(r['start_time_seconds']) // BUCKET) * BUCKET
    scenes[t].append((float(r['peak_probability']), r['sound_class']))
for t in sorted(scenes):
    ev = sorted(scenes[t], reverse=True)
    if len(ev) >= 3:                         # 3+ classes in one window ⇒ a scene
        print(f"{t//60:02d}:{t%60:02d}  " + ", ".join(f"{c} {p:.2f}" for p, c in ev[:8]))
```

Read the output as **scenes**, not rows: sibling classes firing in the same window describe *one* physical event, and its nature is in the *mix*.

- `Explosion + Boom + Burst + Gunshot + Artillery fire` → one loud broadband bang.
- `Wild animals + Roaring cats + Chirp, tweet + Bird` → an outdoor wildlife stretch.
- `Electronic music + Trance + Techno + Dubstep` → the radio's genre.

Two cautions:

- **Do not split this CSV with `awk -F,` or `cut -d,`.** Many class names contain commas (`"Chicken, rooster"`, `"Outside, urban or manmade"`), so those fields are quoted and column tools misread the file. Use the `csv` module.
- A 3+ class cluster is *not* proof of 3+ sounds. Low-peak families are frequently one loud transient spraying near-synonyms.

---

## Tracking a bed class over time (music, speech, ambient)

Some classes are *beds*: they run through most of the file, so the peak-ranked CSV gives them one long row and hides their changes. A continuous class cannot show "vocals stopping" in a block list — the interesting movement is in its *level over time*, usually below the 0.30 summary line.

The raw grid has no floor. Average one class over fixed time windows (e.g. 10 s) and read the curve:

```python
import h5py, numpy as np
f = h5py.File('full_event_log.h5', 'r')
labels = [s.decode() for s in f['labels'][:]]   # plain display names
X = f['framewise_output'][:]                    # (frames, 527)
t = f['timestamps'][:]                          # seconds per frame
i = labels.index('Singing')                     # or 'Music', 'Speech', ...
BIN = 10                                        # seconds per output row
for start in np.arange(0, float(t[-1]) + BIN, BIN):
    m = (t >= start) & (t < start + BIN)
    if m.any():
        avg = float(X[m, i].mean())
        print(f"{int(start//60):02d}:{int(start%60):02d}  {avg:.2f}  {'#' * int(avg * 40)}")
```

How to read it:

- **Sustained low beats isolated high.** The *Reading a peak number* table describes single frames/peaks. A single 0.11 frame is weak evidence; a stable 0.10–0.15 over minutes is real evidence that the class is present at low confidence. Look for *steps* in the windowed average, not single spikes.
- **Read the bed's companions, not the bed itself.** `Music` may sit high across the whole file; the sections show up in `Singing`, instrument classes, or their difference. A drop from ~0.11 to ~0.00 in `Singing` marks an instrumental break even though nothing crossed 0.30.
- **The same averaging works for a family of related classes** (e.g. all singing variants, or an instrument plus its parent) and for finding where a class becomes *absent*.

---

## Five facts about the data you must know

1. **The CSV's inclusion gate is a class-wide peak of 0.02.** A class is listed if its peak *anywhere in the file* reaches 0.02; its blocks are cut at 0.01, so an individual row can carry a `peak_probability` between 0.01 and 0.02. A class whose overall peak stays below 0.02 never appears, even if it truly occurred. The CSV maps *prominent* sounds, not a full census.
2. **Blocks** are cut at onset/offset `0.01` with a **0.5 s minimum duration**, and are labelled by the block's *peak*. A steady 20-minute drone is a single row — use windowed averages (*Tracking a bed class over time*) if its level changes matter.
3. **Only the top 3 blocks per class are exported.** A class showing 3 rows may have had 30. **Never read a row count as an occurrence count, and never compare classes by row count.** Rank by `peak_probability`. A class with three rows is not a class that occurred three times, and a stretch of time with no row for a class is not a stretch where that class was silent.
4. **Times are absolute** seconds from the start of the media (leading silence included).
5. **The delta JSON has the opposite trade-off.** It carries **every** block of a class above 0.05 (no 3-cap — an order of magnitude or two more events per class than the CSV's three, but spread over noticeably fewer classes) and without `average_probability`. So: *CSV = wide but shallow, JSON = deep but narrow.*

---

## Reading a peak number

| Peak        | Meaning                                                                     |
| ----------- | --------------------------------------------------------------------------- |
| ≥ 0.60      | Near-certain — trust the label.                                             |
| 0.30 – 0.60 | Confident event — keep the label, mild hedging is fine.                     |
| 0.10 – 0.30 | Plausible — texture or a hint; verify before asserting.                     |
| < 0.10      | Usually noise, metaphor, or mic handling. Do not build a claim on it alone. |

A peak is model *confidence*, not loudness: a quiet clean event can outrank a loud ambiguous one. It also describes one moment: the same low value repeated across minutes is stronger evidence than its band suggests — see *Tracking a bed class over time*.

---

## Getting more detail

Each step costs more than the last — stop at the first one that answers the question.

1. **A class missing from the CSV?** Check `detailed_events_delta_ai_attention_friendly.json` first: it covers a class down to a 0.05 peak and lists *every* occurrence without the 3-cap. It grows with run length — hundreds of KB for a short clip, a few MB for hours — so **query it per class with `jq`, never dump it whole**:
   
   ```bash
   jq -r 'to_entries[] | "\(.value[0].peak_prob)\t\(.key)"' \
     detailed_events_delta_ai_attention_friendly.json | sort -rn | head -20   # what it covers
   
   jq -r '.["Telephone"][] | "\(.start_time)\t\(.end_time)\t\(.peak_prob)"' \
     detailed_events_delta_ai_attention_friendly.json                        # every phone event
   ```
   
   `delta_trace` is the attack/decay shape, run-length encoded: `{"skip": N}` = N frames of near-zero change. A big first positive value = a sharp attack; many small values = a sustained sound. That shape is what distinguishes a real event from a metaphor (see *Model quirks*).

2. **Below 0.05, or a class in neither the CSV nor the JSON?** Go to the raw matrix — `full_event_log.h5`, `framewise_output` `(frames × 527)`, no floor at all:
   
   ```python
   import h5py
   f = h5py.File('full_event_log.h5', 'r')
   labels = [s.decode() for s in f['labels'][:]]   # full display name, commas included
   X = f['framewise_output'][:]        # (frames, 527)
   i = labels.index('Explosion')
   print(X[:, i].max())                # peak for that class over the whole file
   ```

---

## Model quirks (why a label can be wrong)

PANNs was trained on web audio, so it reaches for "semantic metaphors":

- Footsteps → **Animal**
- Mic / cable rubbing, wind → **Thunder** / **Rain**
- Distant or reverberant speech → **Speech** (present but not transcribable)
- Rhythmic machine → **Printer** / **Vacuum**

And: sounds close to the microphone (handling, breathing, a cough) produce the *largest* peaks of all and are device noise, not content. Before writing a confident event into the timeline as fact, check that it has a plausible on-screen cause.

---

## Appendix — Shapash "Acoustic DNA" 

You can run shapash too on it. 

The server explains a chosen class by the other classes that co-occur with it — its "Acoustic DNA", literal or metaphorical. The terminal-first version, when the repo is present:

```bash
python3 <REPO>/scripts/Shapash_visualization/launch_correlations_dashboard.py <PATH_TO_H5> --target "<SOUND_CLASS>"
```

`<REPO>` is your checkout of `audioset_tagging_cnn`. Server numbers are Shapley *contributions* (roughly 10% of the CSV's probabilities) — calibrate with `max` and never compare them directly to CSV peaks. Full detail: `<REPO>/docs/acoustic_dna_terminal_protocol.md`.

---

