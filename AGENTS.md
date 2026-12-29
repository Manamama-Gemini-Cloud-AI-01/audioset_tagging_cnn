# Technical Documentation

**Source:** Adapted from the original PANNs repository: https://github.com/qiuqiangkong/audioset_tagging_cnn

## 1. Overview

The main script is `audioset_tagging_cnn_inference_6.py` one. This script is a heavily modified inference tool for the PANNs (Pretrained Audio Neural Networks) models, which primary function is to perform **sound event detection (SED)** on the audio track of any given media file. It identifies what sounds are present at any given moment and generates a series of outputs, including data files and video visualizations.

The core of the script is its ability to take a pretrained model, feed it an audio waveform, and produce a time-stamped probability matrix of the 527 sound classes from the AudioSet ontology.

Also there are other experiments here, e.g. /audioset_tagging_cnn/scripts/Shapash_visualization oe. 

## 2. Core Dependencies

- **PyTorch & Torchaudio:** For loading the model and performing tensor operations.
- **TorchCodec:** For high-performance, sample-accurate, and memory-efficient audio chunked decoding.
- **NumPy & SciPy:** For numerical data manipulation.
- **Matplotlib:** For generating the static and dynamic "Eventogram" visualizations.
- **MoviePy:** For creating the final video outputs, including the animated marker and overlaying the visualization onto the source video.
- **FFmpeg (system dependency):** Used extensively for media inspection (`ffprobe`) and all video/audio processing tasks (re-encoding, overlaying).

## 3. Execution Flow

The script operates in a single mode: `sound_event_detection`. The process is as follows:

### Step 1: Initialization and Media Inspection

1. **Argument Parsing:** The script accepts one or more paths (files and/or folders via `-d`). Only the input path is required: `--model_type` defaults to `Cnn14_DecisionLevelMax`, `--checkpoint_path` is resolved from `CHECKPOINT_DIRS` (echoed so the choice is visible), and CUDA is used automatically when present (`--no_cuda` forces CPU). `main()` expands folders with `collect_inputs()` and runs the pipeline once per file with a single model load.
2. **Device Selection:** It automatically selects a CUDA device if available, otherwise falls back to CPU.
3. **Output Directory:** It creates a unique output directory named after the input file (e.g., `my_video.mp4_audioset_tagging_cnn/`).
4. **Media Probing (`get_media_metadata`):** It uses `ffprobe` to extract critical metadata from the input file, including duration, FPS, and resolution. This information is vital for the subsequent visualization steps.
5. **VFR Check:** It checks for Variable Frame Rate (VFR) video. If detected, it re-encodes the video to a Constant Frame Rate (CFR) temporary file to prevent audio/video synchronization issues in the final render. This is a critical robustness feature.

### Step 2: Model Inference

1. **Model Loading:** It loads the specified PANNs model (e.g., `Cnn14_DecisionLevelMax`) and the pretrained weights from the checkpoint file.
2. **Audio Loading & Resampling:** It uses `torchcodec` (falling back to `torchaudio`) to decode the audio, converts it to mono, and resamples it to the model's required sample rate (e.g., 32000 Hz).
3. **Chunked Processing:** To handle long audio files without running out of memory, the script processes the audio in 3-minute chunks. It iterates through the waveform, feeding each chunk to the model.
4. **Inference:** For each chunk, the model outputs a `framewise_output` tensor, which is a matrix of `(time_steps, classes_num)` containing the probability of each of the 527 sound classes for each frame.
5. **Max-Pooling to the Master Grid:** Each chunk's raw frames are max-pooled down to the single `--ui_fps` grid (peak-preserving, so short transients survive) and written simultaneously to the HDF5 master and to the in-RAM buffer, so the two cannot diverge. The grid is **the model's decision clock** (default 3.125 Hz = 32 hops per row), not the hop clock: pooling a multiple of `interpolate_ratio` keeps whole decisions per row instead of straddling 1.6 of them, which is what 5 Hz did before v6.17.

### Step 3: Visualization and Data Export

1. **Eventogram Generation (`matplotlib`:
   
   * **Static Image:** It generates a static PNG (`eventogram.png`) showing a spectrogram of the entire audio file on top and a heatmap of the top 10 most prominent sound events on the bottom. It dynamically calculates the left margin to ensure y-axis labels are never cut off. **Known limitation:** those ten rows are chosen by peak probability across the whole file, so a brief or heavily attenuated event (a distant explosion, a single footstep) can be entirely absent from the PNG even though it is present in the HDF5, the CSV summary and the Plotly dashboard. Use the dashboard or `detailed_events_delta_ai_attention_friendly.json` when a faint event matters.
   
   * **Dynamic Video (Optional):** If `--dynamic_eventogram` is used, it generates a video where the eventogram is a moving window, showing the top 10 events local to the current playback time.

2. **Video Rendering (`moviepy`):
   
   * It creates a video clip from the generated eventogram image.
   
   * It adds an animated red marker that moves across the eventogram, synchronized with the audio timeline.
   
   * It attaches the original audio to this visualization.
   
   * If the source was a video, it uses `ffmpeg` to overlay the eventogram video (with adjustable translucency) onto the original source video.

3. **Data Export:**
   
   * `full_event_log.h5`: A detailed HDF5 file (wide matrix format inside, `framewise_output` dataset) logging every detected sound event probability for every time frame. Replaced the old CSV to save disk space; this is the **primary input** for the Shapash dashboard.
   
   * `summary_events.csv`: A user-friendly summary that identifies continuous blocks of sound events. Every class whose peak reaches **0.02** is included — inclusion is an absolute floor and is deliberately *not* tied to the eventogram's top-10 ranking, which would silently delete faint-but-real events.
   
   * `detailed_events_delta_ai_attention_friendly.json`: A momentum-aware map of sound events using probability deltas, specifically optimized for AI attention mechanisms. It uses **Run-Length Encoding (RLE)** to collapse periods of steady-state audio into `{"skip": N}` markers, making it significantly more token-efficient for AI readers. It is the primary tool for forensic analysis of **attacks**, **decays**, and **rhythm**.
   
   * `interactive_dashboard.html`: A self-contained, portable Plotly dashboard covering **all 527 classes** (searchable), not a top-N subset. **The legend is alphabetical (case-insensitive), not AudioSet index order** — in index order the first ten entries are all speech-related and the rest follow a taxonomy nobody knows by heart, so a class could only be found by reading the whole wall of links; sorted by name, one column can be scanned and toggled. Sorting happens in Python, which also keeps the HTML byte-stable across reruns. Default visibility is data-driven — a trace is drawn by default when its own peak reaches **0.05**. The hover is a **compact custom tooltip** (top 12 classes at the hovered frame, ranked descending, with a colour swatch per row and a `… N more ≥ 0.005` footer). The native `x unified` legend is hidden by CSS: with 100+ drawn traces it renders ~3,000 px tall and Plotly clips it to the plot box, which left only the *tail* of the list (the near-zero classes) on screen while the strongest events were cut off above the top edge. Unified hover is still switched on for its spike line and hover events; `layout.hoversort` is kept but only matters if the legend is ever shown.

   * `summary_manifest.json`: **No longer produced by this script.** It belongs to the 6.0.x/6.1/6.2 archive versions; v6.13 emits the five artifact types above.

## 4. Shapash Correlations Dashboard

Located at `scripts/Shapash_visualization/launch_correlations_dashboard.py`, this tool provides a deep-dive into acoustic correlations. It uses a Random Forest regressor to explain why a specific sound was detected by looking at the presence of other sounds as features.

**Workflow:**

1. **Step 1 (Inference):** Run `pytorch/audioset_tagging_cnn_inference_6.py` on your audio/video file.
2. **Step 2 (Visualization):** Run `launch_correlations_dashboard.py` on the resulting `full_event_log.h5`.

### 4.1 Forensic Analysis via Shapash Dashboard

The `launch_multi_target_dashboard.py` script provides a deep-dive into acoustic correlations. 

#### The "Classifier Trick" (Custom Bridge)
To enable the interactive UI, the script employs a sophisticated monkeypatch. Since we use a `RandomForestRegressor` for the acoustic brain, `shapash.SmartExplainer` would normally refuse to render UI components (like the class target dropdown), as it expects a classifier. To bridge this:
1.  **Monkeypatching:** The script defines a `MultiOutputPredictProba` wrapper and assigns it to `model.predict_proba`.
2.  **Masquerading:** It assigns a dummy `model.classes_` array to the regressor, allowing it to masquerade as a classifier to the `SmartExplainer` framework.
3.  **UI Enablement:** This bypass forces `shapash` to generate the interactive target class dropdown, which then drives the entire diagnostic interface.

#### How to Read the Unified Acoustic Brain Dashboard
The dashboard allows you to interrogate the model's logic for any specific detected sound event.

1.  **Class Dropdown (The Target Selector):** This is the "steering wheel" of the dashboard. When you select a class (e.g., "Laughter"), it triggers the model to explain which of the 527 acoustic features (sounds) were most responsible for pushing that detection probability up or down.
2.  **Feature Importance (The Recipe):** Displays the top features contributing to the selected class. If unexpected sounds appear here (e.g., "Vacuum" when detecting "Laughter"), investigate for environmental "Semantic Noise."
3.  **Feature Contribution (The Interaction Curve):** Visualizes the specific relationship between a feature intensity and its impact on the target class. 
    *   *Positive Slope:* The feature strongly promotes the target sound.
    *   *Negative Slope:* The feature acts as an inhibitory signal (i.e., when this is loud, the target is unlikely).

## 5. Model Performance & Personality Analysis

Based on cross-model comparison tests (e.g., "duck chase" and "marketing hall" recordings), the available PANNs models exhibit distinct behaviors:

### 1. The Cautious Listener (`Cnn14_DecisionLevelMax_mAP=0.385.pth`)

* **Personality:** Sober, conservative, and precise.
* **Pros:** The only model supporting full **Sound Event Detection (SED)** with high-res `framewise_output`. Excellent for precise time-stamping and capturing short, sharp events (like a car "toot").
* **Cons:** Lower overall sensitivity; can miss faint background sounds.
* **Verdict:** **Primary daily-driver** for timeline-accurate analysis.

### 2. The Enthusiastic Amplifier (`Cnn14_mAP=0.431.pth`)

* **Personality:** Overconfident and aggressive.
* **Pros:** High sensitivity; finds "Dog" or "Speech" even in noisy or distant recordings.
* **Cons:** High False Positive rate (hallucinates detail). Only supports **Global Tagging** (no timeline).
* **Verdict:** Best for general "Cast List" identification of long clips.

### 3. The Sensitive Hybrid (`Wavegram_Logmel_Cnn14_mAP=0.439.pth`)

* **Personality:** Sharp but fragile.
* **Pros:** Strongest overall detection (best mAP). Balanced sensitivity between species (e.g., identifies both Dog and Duck correctly).
* **Cons:** Computationally heavier. Prone to padding-related `RuntimeError` on very short (<2s) clips. Global tagging only.
* **Verdict:** Best for complex multi-source scenes where high accuracy is required.

### 4. Technical Constraints

* **The 16k Model:** Requires strict 16kHz/512 window configuration; currently incompatible with the 32kHz pipeline.
* **Sensitivity Thresholding:** PANNs is fundamentally a "Change Detector." The **Detailed Delta JSON** is recommended for distinguishing between biological sources and human imitation (performance).

### 5. Pragmatic Interpretation: Acoustic Metaphors

Because the model was trained on diverse web audio, it often uses "semantic metaphors" to describe sounds it doesn't have a specific label for. The **Detailed Delta JSON** allows an analyst to look past the label and see the **physical signature**:

* **"Horse/Clip-clop"** → Rhythmic high-heel footsteps on hard pavement.
* **"Printer/Vacuum"** → The whirring of grinders or the pulsing of pumps in industrial machines (e.g., coffee makers).
* **"Thunder/Rain"** → Microphone handling noise, cable friction, or wind hitting the device.
* **"Animal"** → The rhythmic locomotion of the person carrying the recording device.

By analyzing the **Deltas** (Attack/Decay) and **Skips** (Steady state), an AI or human can perform "Acoustic Archeology" to reconstruct the physical reality of the scene.

## 6. Key Technical Details

- **Execution Context:** No `cd` and no shell wrapper. `utils/config.py` anchors `metadata/class_labels_indices.csv` to its own location, and the inference script anchors the dashboard launcher and the docs template to `PROJECT_ROOT`, so it can be invoked from any working directory and from any clone. (The deleted `audio_me.sh` existed only to `cd` there and to supply `--cuda`/model/checkpoint defaults; those defaults now live in `build_parser()`.)
- **Eventogram X-Axis Alignment:** The alignment of the animated marker with the static eventogram image is achieved by dynamically calculating the plot's left margin based on the pixel width of the y-axis labels, and then using those same fractional coordinates to guide the marker's animation. This ensures perfect synchronization.
- **Memory Management:** The use of 3-minute chunks for inference is a key feature that allows the script to process very large files without consuming excessive RAM.
- **Auto-Sanitization:** The script includes a "Sanitary Gate" that automatically uses FFmpeg to transcode corrupt audio streams (e.g., missing MPEG headers) into clean PCM format before loading.

## 7. Usage Example

```bash
# Minimal: model type, checkpoint and device are resolved automatically
python3 pytorch/audioset_tagging_cnn_inference_6.py /path/to/your/video.mp4

# Explicit, and with an eventogram video
python3 pytorch/audioset_tagging_cnn_inference_6.py /path/to/your/video.mp4 \
    --model_type=Cnn14_DecisionLevelMax \
    --checkpoint_path=/path/to/Cnn14_DecisionLevelMax_mAP=0.385.pth \
    --dynamic_eventogram

# A whole folder: the model is loaded once, then reused for every file
python3 pytorch/audioset_tagging_cnn_inference_6.py -d /path/to/folder --recursive
```

Batch notes: inputs may be files, folders, or both (`-d` is repeated freely); duplicates are dropped; ordering is lexical and stable, so an interrupted batch is resumable thanks to the idempotency stage. Per-file failures are caught and reported instead of aborting the run, and the process exits non-zero if any file failed. `--shapash` is ignored for multi-file runs because it is a foreground server.

### Symlinks and aliases (v6.16.0)

- **The script resolves its own path first.** `__file__` keeps the *link's* path, so the old `dirname(__file__)/../utils` only worked because the real script lived in `pytorch/`; launched through the repo-root convenience alias `audio_tag.py -> pytorch/audioset_tagging_cnn_inference_6.py` it pointed one directory above the repo and died with `ModuleNotFoundError: No module named 'utilities'`. `SCRIPT_FILE = os.path.realpath(__file__)` now anchors the `sys.path` insert, `PROJECT_ROOT`, the AI-guide copy and the Shapash launcher, so every spelling of the path behaves identically. `utils/config.py` uses `realpath` for the same reason.
- **Recursive scans follow linked folders.** `os.walk()` does not descend into symlinked directories, so a batch tree assembled out of links (`clips/ -> /mnt/drive/clips`) was silently half-processed. `_scan_media()` is a stack-based walker with a `realpath` visited-set as its loop guard. A symlink *file* is accepted when either its own name or its target's name carries a media extension (`current -> rec001.wav`).
- **Dedup by target, artefacts by alias.** `collect_inputs()` de-duplicates on `realpath` (one file reached through two links is processed once) but returns the path **as given**, and the output folder is named from that spelling *including its extension* (`alias_tone.wav_<ckpt>_audioset_tagging_cnn/`). A folder of aliases therefore stays a self-contained batch folder, instead of scattering artefacts next to whatever the links point at — which may be a read-only or removable mount. `utilities.get_filename()` is deliberately *not* used for this: it `realpath()`s its argument, so `alias_tone.wav -> tone.wav` used to produce `tone_<ckpt>_audioset_tagging_cnn/`. Keeping the extension also stops `clip.wav` and `clip.mp3` (same stem, different containers) from sharing one folder; see §20.

### Quick Reference Table for Your Files

| Your .pth file                       | Required --model_type    | Expected behavior in your script                | Notes / Recommendation                    |
| ------------------------------------ | ------------------------ | ----------------------------------------------- | ----------------------------------------- |
| Cnn14_DecisionLevelMax_mAP=0.385.pth | `Cnn14_DecisionLevelMax` | Full SED + eventogram (your current baseline)   | Keep using for precise timestamps         |
| Cnn14_mAP=0.431.pth                  | `Cnn14`                  | Good tagging, weaker localization               | Test for comparison on speech strength    |
| Cnn14_16k_mAP=0.438.pth              | `Cnn14_16k`              | Slightly better mAP, needs 16 kHz input ideally | Try if distant speech detection improves  |
| Wavegram_Logmel_Cnn14_mAP=0.439.pth  | `Wavegram_Logmel_Cnn14`  | Potentially strongest overall, hybrid input     | Recommended next test — best paper result |

The values in the model's names correspond to the mAP on AudioSet eval 

You can download them via e.g.  `wget https://zenodo.org/record/3987831/files/Wavegram_Logmel_Cnn14_mAP%3D0.439.pth?download=1` 

## 8. Strategic Roadmap & Modern Research (2024 Context)

While PANNs (2020) remains a highly reliable "Toyota Hilux" for audio analysis, recent research (2023-2024) has introduced significant architectural upgrades and paradigm shifts.

### 1. The "State of the Art" Gap

Modern successors have pushed the performance boundaries beyond the original PANNs mAP of 0.439:

- **ConvNeXt-Audio (2023):** Achieves **0.471 mAP** by replacing the Cnn14 backbone with a ConvNeXt architecture. It is more accurate and uses 3x fewer parameters (Paper: `2306.00830`).
- **Transformers (AST/MAE):** Moving away from CNNs toward Audio Spectrogram Transformers. These are "smarter" at global context but often heavier and less precise for millisecond-level Sound Event Detection (SED) than this repo's implementation.
- **Synthio (2024):** Explores augmenting datasets with synthetic audio generated by LLMs to improve niche sound detection (Paper: `2410.02056`).

### 2. Strategic Assessment: Codebase Longevity

- **Verdict:** This codebase is **"Classic but not Obsolete."**
- **Core Strength:** Its **Temporal Precision** for Sound Event Detection (SED) and unique **Detailed Delta JSON** (Acoustic Archeology) output make it superior to many modern "tag-only" models for forensic analysis.
- **Recommendation:** Do not rewrite the infrastructure. Instead, perform an **"Engine Swap"**: Keep the high-value "glue code" (MoviePy sync, Eventograms, RLE JSON export) and focus on integrating modern backbones (like ConvNeXt) into the existing inference pipeline.

### 3. How to Search for Future Discoveries

To stay updated with the latest AI audio research, use the Hugging Face Papers API via `curl` to bypass CLI version mismatches:

```bash
# Search for recent audio classification papers
curl -s "https://huggingface.co/api/papers/search?q=audio+classification+AudioSet&limit=10" | jq '.[] | {id: .paper.id, title: .title, date: .publishedAt}'

# Fetch full markdown summary of a specific paper (e.g., ConvNeXt paper)
curl -s -H "Accept: text/markdown" "https://huggingface.co/papers/2306.00830"
```

## 10. HDF5 Bottleneck Removal (CPU Saturation)

To achieve 100% CPU utilization (800% on 8 cores), the HDF5 logging pipeline was optimized:

- **No In-Loop Compression:** Single-threaded Gzip compression was removed from the inference loop. This prevents the "GIL Lock" that previously caused the CPU to idle while waiting for one core to compress a chunk.
- **Pre-Allocation:** HDF5 datasets are now pre-allocated based on the file duration. This eliminates the metadata overhead of resizing the file 170+ times during the run.
- **Buffered Writes:** Redundant `h5_file.flush()` calls were removed, allowing the OS to manage disk I/O in the background without stalling the AI math.

## 11. Performance Baseline (Verified 2026)

On an 8-core CPU system (Ubuntu), the optimized pipeline achieves:

- **Throughput:** ~20x real-time speed (8.6 hours of audio analyzed in <26 minutes).
- **RAM Footprint:** Constant 3.2 GB Max RSS (No swapping).

On Android/Termux (aarch64) with the `master` stable branch (CBR MP3 + HDF5 Visualization):

- **Throughput:** ~3.2x real-time speed (1.5 hours of audio analyzed in ~26 minutes).
- **RAM Footprint:** ~3.8 GB Peak RSS (Comfortably within 5.7 GB RAM limit).
- **Stability:** CBR pre-encoding + HDF5 persistence eliminates decoder-drift and 'libmpg123' sync errors on long-form (1h+) media.
- **Superseded 2026-12-29 (current torch 2.15 stack):** see the dated note below — the old 3.2x/3.8 GB numbers are from the 2026 wheels, before PyTorch's Termux build improved.

### Termux current measurement (2026-12-29, same Android 11 device, kernel 4.14)

The old section above and the Proot comparison below were written when the Termux wheel behaved very differently. On the current stack — **Torch 2.15.0, Torchaudio 2.11.1, Torchcodec 0.17.0, Python 3.14.6** — the same phone ran `audio_tag.py` on the 2 min 3 s m4a from `termux-microphone-record` (8 kHz mono AAC, 12.2 kb/s) through all five artifacts (HDF5, PNG, Plotly HTML, CSV, delta JSON; no video) with:

- **Total: wall 66.4 s | since exec 86.0 s | cpu 106.3 s | peak RSS 2905 MB | ram free 2165 MB** (1.86x real-time for the artifact-heavy short-file pipeline; the short clip pays the CBR transcode/model-load overhead that long-file throughput hides).
- **Proot Debian vs native Termux:** now only **~5–10% faster in Proot** (Debian's OpenMP setup is the remaining edge), not the ~2x gap measured earlier. The old Proot table/H1–H4 hypotheses below are kept as history from the older wheels; do not use them to predict current Termux performance or to justify avoiding native Termux.
- **h5py warning:** HDF5 2.3.1 is loaded against an h5py built for 2.2.0 (`UserWarning`); non-fatal in this run.
- **Native mic output:** `termux-microphone-record` defaults to 8 kHz mono AAC 12.2 kb/s and an unfinished MP4/M4A while recording (no `moov`/audio stream visible until finalised). For analysis pass `-r 48000 -b 192 -c 1`; for live capture use a WAV/PCM stream/FIFO (or the segmented fallback in `pytorch/audioset_tagging_cnn_live.py`).

Measured 2026-11-21 on the 4-thread i5-5200U host (56-minute video, no video flags):

- **Full run:** 7:23 wall clock (~7.6x real-time), 139% CPU, 2.2 GB peak RSS, 0 swaps.
- **Dashboard-only rerun** (HDF5 present, one artifact deleted): ~18 s, with the model and the audio transcode both skipped.

Measured 2026-12-07 on the same host, **v6.17.0** (3.125 Hz master grid), a whole folder in one process — 4 files, 12 h 32 m of audio, every artifact except video:

| File | Duration | Native SR | Wall | Speed | CPU |
|---|---|---|---|---|---|
| `2026-07-14 08.49.26.mp3` | 10:45:11 | 16 kHz | 3,227.5 s | **12.0x** | 5,770 s |
| `RECORDING.mp3` | 2:07 | 16 kHz | 16.0 s | 7.9x | 20 s |
| `artist_2024-01-07…mp3` | 1:21:48 | 11.025 kHz | 379.7 s | 12.9x | 707 s |
| `track.mp3` | 22:38 | 48 kHz | 128.0 s | 10.6x | 215 s |
| **Batch** | **12:32** | — | **1:02:39** | **12.0x** | 178 % CPU |

- **Peak RSS 5,499 MB** (`time -v`: 5,630,872 KB), `Swaps: 0`, exit 0. 215 chunks for the 10 h 45 m file, 15 s each.
- **It was a near miss, not a comfortable pass.** `earlyoom` fires at 10 % of RAM (785 MB); the lowest `MemAvailable` during the run was **977 MB** — about 190 MB of margin. The earlier failures on the same file died at 3,705 MB RSS because the desktop was holding ~2.6 GB more. **Peak RSS is therefore not a constant of the pipeline, it is a budget**: the same job that is killed at 3.7 GB on a busy desktop completes at 5.5 GB on an empty one.
- **The peak stage moved.** At 5 Hz the wall was the Static Eventogram (`stft_viz` + `np.log` copy + Agg raster ≈ 1.2 GB of arrays). At 3.125 Hz the PNG fits comfortably and the peak is the **Plotly dashboard**: 63.8 M floats in Python lists (≈2.0 GB) + `json.dumps` string (0.66 GB) + the f-string copy (0.66 GB) + ~2 GB baseline ≈ 5.4 GB.
- **The per-file report lines are process-wide, not per-file.** `ru_maxrss` is a high-water mark that never falls, so all four files print `peak RSS 5499 MB` (including the 2-minute one), and `swapped out 515 → 160 → 147 → 139 MB` is `VmSwap` *at report time* as pages are swapped back in. Only the batch total is trustworthy. Fix planned.



**Historical (pre-2.15 wheels; superseded by the 2026-12-29 note above — current Proot edge is only ~5–10%):**

More results, further to: `time python test_specs.py` tests: 

| Category                  | Proot Debian (6.17 kernel) | Termux (4.14 Android kernel) | Ratio / Winner           |
| ------------------------- | -------------------------- | ---------------------------- | ------------------------ |
| **Wall time** (full diag) | **53.3s**                  | **106.9s**                   | **~2.0x** Proot          |
| **CPU %**                 | 345%                       | 411% (but misleading)        | Proot more effective     |
| **User time**             | 178.6s                     | 362.8s                       | ~2x more work in Termux  |
| **System time**           | **5.4s**                   | **76.9s**                    | **~14x** more overhead   |
| **Minor page faults**     | **718k**                   | **6.73M**                    | **~9.4x** more in Termux |
| **Involuntary ctx sw.**   | **27k**                    | **1.83M**                    | **~67x** more in Termux  |



### Detailed Rediscussion of Hypotheses (Now With Both Sides)

**Update 2026-12-29:** With PyTorch 2.15.0 the native Termux build improved enough that the old ~2x Proot wall-time gap collapsed to ~5–10% (Debian's better OpenMP accounts for the remainder). The text below documents what the old wheels did and why; treat it as historical diagnosis, not current guidance.

**H1 — BLAS / Threading Backend (Primary culprit)**

- **Proot**: Uses proper **OpenBLAS + libgomp**. Thread scaling shows real (though imperfect) gains. Matmul benefits from multi-threading.
- **Termux**: USE_EIGEN_FOR_BLAS=ON dominates despite OpenBLAS being linked. Scaling is **dead** — 8 threads perform almost identically to 1 thread. This is the biggest single reason for the original script's 176% vs 403% CPU utilization.
  → Eigen in this Termux wheel is not effectively using OpenMP / multi-core for the dense linear algebra that PyTorch falls back to.

**H2 — Memory Allocator & Page Fault Pressure**

- Proot (glibc ptmalloc) reuses memory cleanly → very low minor faults (5.7k in churn test).
- Termux (bionic + scudo/jemalloc-like) releases pages aggressively between chunks → **~12x more minor faults** in the short test, and it scaled to **14x** in the real audio run.
  Cold/warm access ratio is also worse (2.01x vs 1.23x). Android’s allocator + older kernel interacts poorly with PyTorch’s caching allocator under repeated large tensor churn.

**H3 — Thread Scheduling & Kernel Friction**

- Proot: Very low involuntary preemptions (good cache behavior).
- Termux: Extremely high involuntary switches (ratio 306 vs 0.65). The Android kernel (4.14, heavily patched for mobile) + Termux’s LD_PRELOAD (libtermux-exec-direct-ld-preload.so) + possible cpuset/background restrictions keep kicking threads off cores. This destroys locality for convolution and matmul kernels.

**H4 — Raw Hot-Path Throughput (CNN ops)** Proot is **substantially faster** on the exact operations the audio script uses:

- MelSpectrogram: **198ms** vs **364ms** (~1.83x)
- Conv2d block4 (heaviest): **99ms** vs **227ms** (~2.3x)
- MiniCnn14 forward: **354ms** vs **649ms** (~1.83x)

This directly explains why the real inference loop runs ~2x faster in Proot even though both environments "see" 8 cores.









## 12. Plotly Dashboard: The "Staircase" Bug Post-Mortem

Historically, the interactive Plotly dashboard exhibited "blocky" or "staircase" shaped traces. 

- **The Cause:** A "State Mismatch" where the Plotly phase was accidentally using high-resolution forensic data (100 Hz) but attempting to plot it against a low-resolution visualization timeline (5 Hz).
- **The Fix:** The dashboard stage was moved to immediately follow the eventogram stage, so it uses the single master grid before any forensic reloads occur. This ensures organic, smooth, and time-accurate traces.

### 4. Video Rendering Speed Hack (v6.6.3 Update)

To enable full-length video visualization on mobile devices (Android/Termux), the rendering pipeline was refactored to eliminate the "Rendering Bottleneck" caused by redundant Matplotlib and MoviePy compositing calls.

* **The Problem (30 FPS Redundancy):** Previously, both Static and Dynamic modes redrew the entire visualization 30 times per second. Since the internal data resolution is downsampled to 2 FPS, the script was performing identical, expensive calculations 15 times for every unique data point. This locked the CPU's Global Interpreter Lock (GIL), preventing multi-core utilization.
* **The Solution (Data-Synchronous Caching):**
  * **Precompute Phase:** All "Top 10 Events" and "Adaptive Window" logic is now executed once per unique data frame (2 FPS) before rendering begins.
  * **Frame Caching:** The `make_frame` function now caches the last rendered image. For 14 out of every 15 video frames, it simply returns a pre-rendered buffer from RAM, bypassing Matplotlib and MoviePy's blending engine entirely.
  * **OO-Matplotlib Transition:** Switched from `pyplot` to the Object-Oriented API for thread safety and faster canvas draws.
* **Results:** 
  * **Speed:** Rendering jumped from ~17 it/s to **130+ it/s** (a ~7x improvement).
  * **Efficiency:** CPU utilization increased from ~150% to **460%+**, finally saturating all available cores for encoding.
  * **Mobile Impact:** This optimization makes `--dynamic_eventogram` viable on Android devices, where CPU cycles are precious.

## 10. Shapash Unified Dashboard (Performance & Logic)

The "Unified Acoustic Brain" (`launch_multi_target_dashboard.py`) is designed for sub-10 second execution on Android/Termux through four key optimizations:

1. **The "Tiny Forest" Strategy:** It uses a Random Forest with only 10 estimators and a max depth of 5. While small, this is sufficient to capture the dominant acoustic correlations (e.g., "Music" correlating with "Piano") without the heavy compute cost of a 100+ tree model.
2. **Strategic Sampling:** Instead of explaining every single time-frame (which could be 30,000+ for a 5-minute clip), it samples 200 representative points. This "High-Resolution Snapshot" approach reduces SHAP calculation time from hours to seconds.
3. **Unified Ingestion:** The model trains on all 527 sound classes as features simultaneously. This allows the dashboard to show how different sounds compete or coexist in the same environment.
4. **Identity Masking:** To prevent "Semantic Noise," the script automatically masks self-correlations. A sound is never allowed to "explain" itself, forcing the model to find the most relevant *external* predictors (e.g., explaining "Bark" via "Animal" or "Dog").

## 12. Strategic Roadmap: Aesthetic Decoupling (Plan)

While the **Surgical Load** refactor (v6.8.12) solved the audio loading bottleneck, a secondary **Aggregation Creep** still exists in the visualization pipeline. For ultra-long archives (100h+), storing the summary data in RAM becomes a new O(n) bottleneck.

### 1. The Concept: "Canvas-Bound Resolution"

The current script "over-samples the canvas"—feeding 180,000 data points into a PNG file that is only 1,275 pixels wide. 

### 2. Proposed Solution: The Visual Cap

- **Decoupled Streams:** Distinguish between the **Forensic Stream** (full master grid written directly to disk) and the **Visual Stream** (summarized data for the Eventogram and Dashboard).
- **Fixed-Width Aggregation:** Cap the horizontal resolution of the in-RAM visual arrays (`stft` and `framewise_output`) to a constant value (≈8,000 columns for the dashboard; the PNG needs ~1,300).
- **Running Max-Pool:** Collapse columns with a peak-preserving max-pool, so a 10 ms click is still drawn as a dot in a 10-hour overview.

### 3. Measured status after v6.17.0 (2026-12-07, 10 h 45 m file)

The 3.125 Hz grid fixed the *PNG's* memory problem by shrinking it 37.5 %; it did **not** fix the dashboard's, because the dashboard is O(rows × 527) in Python objects, not in pixels:

| Artifact at 121,083 columns | Size | Verdict |
|---|---|---|
| `full_event_log.h5` | 505 MB | fine (was 674 MB at 5 Hz) |
| `interactive_dashboard.html` | **656 MB** | **unusable in a browser** — 1.3x the HDF5 |
| `detailed_events_…json` | 1.96 MB | fine (RLE works) |
| `summary_events.csv` | 48 KB | fine |
| `eventogram.png` | 411 KB | fine |

The 656 MB is 656 million characters of JSON: 527 traces × 121,083 points, i.e. ~15x more points than a ~1,200 px canvas can show. At the 8,000-column cap the same dashboard is ~4.2 M points ≈ **42 MB** (15x smaller), hover and click-to-seek intact at ~4.8 s granularity on this file, while the HDF5 keeps all 121,083 rows for forensics. This is now the single highest-value fix in the pipeline — not for RAM alone, but because a 656 MB HTML cannot be opened by the human it was made for.

### 4. Expected Impact

- **RAM Scaling:** Transition from **O(n)** (linear growth) to **O(1)** (constant footprint) for the visual consumers.
- **Stability:** Analyzing a 10,000-hour file will consume the same amount of RAM as a 10-minute file, and produce a dashboard of the same size.
- **Infinite Analysis:** Enables "Forever Recorders" to be analyzed in a single pass on 8GB machines without ever triggering a Swap-storm.

## 13. Operational Insights & Cross-Tool Integration (2026 Update)

### 1. High-Resolution Inference Safety

Contrary to standard research scripts, running `pytorch/audioset_tagging_cnn_inference_6.py` (v6.13.x) on full tracks is **not "scary"** for system resources or terminal context. 

- **Terminal Hygiene:** The script is engineered to output only concise high-level progress and info messages (e.g., "Chunk at Xm finished"). The three per-chunk `DEBUG:` prints that had survived from development (`Native Chunk Samples`, `Range … Raw Samples Shape`, `Processed Chunk Shape`) were removed in November 2026 for exactly this reason: they doubled the log volume of a batch for information that is derivable, so a 41-minute folder produced 28 lines of shapes that no reader needed.
- **Data Redirection:** All massive probability matrices and frame-wise logs are redirected directly to disk (`full_event_log.h5`). 
- **CLI Compatibility:** The Gemini CLI environment safely handles any unexpected long printouts by redirecting them to temporary files, ensuring your active context window remains clean for analytical reasoning.

### 2. The "32kHz Ritual" (Inference vs. Native SR)

You may notice that **Inference SR** (32,000 Hz) is often higher than the **Native SR** (e.g., 16,000 Hz). 

- **Mandatory Compatibility:** The CNN models were trained exclusively on 32kHz audio. 
- **Acoustic Focus:** Upsampling does not add new information, but it prevents the model from perceiving the world as "half-speed/octave-lower." It ensures the mathematical "paintbrushes" of the model land on the correct frequencies.

### 3. Environment & Dependency Hacks

- **The Numba/Coverage Conflict:** Some environments (Ubuntu 24.04+) have a version clash between `numba` and `python3-coverage`. If `AttributeError: module 'coverage.types' has no attribute 'Tracer'` occurs, **uninstall the system coverage package** (`sudo apt remove python3-coverage`).
- **The "Hollow" Torchaudio:** If `AttributeError: module 'torchaudio' has no attribute 'info'` occurs, it indicates a binary mismatch (often after a `whisperx` update). The script now detects this and recommends a clean reinstall of `torch` and `torchaudio` via the `--extra-index-url` provided in the "Tips" section.

### 4. Forensic Complement: Essentia

While PANNs excel at identifying the **"Physical Reality"** (e.g., specific instruments, textures, or "Acoustic Metaphors"), it does not track musical grammar like Tempo or Key. To achieve a complete "Acoustic Archeology" profile, integrate **Essentia**:

## 14. Work Log (June 2026)

- **Sanitized Video Handling:** Implemented a "Sanitary Audio Gate" (the `sanitize` stage) in `pytorch/audioset_tagging_cnn_inference_6.py` to automatically extract audio from video/non-supported containers to an intermediate MP3 using `ffmpeg`.
- **TorchCodec Transition:** Replaced `soundfile` with `torchcodec` for sample-accurate, memory-efficient chunked audio decoding.
- **CBR Stabilization:** All input files are pre-processed to CBR MP3 (41 kbps) to eliminate MP3 seek-drift. The transcode is transient: written to the system temp directory and deleted at the end of the run. It is skipped entirely when neither inference nor a video render is requested.
- **HDF5 Visual Persistence:** Added `stft_viz` dataset to HDF5, ensuring background spectrogram visualization is preserved across reruns.
- **Interactive Dashboard Enhancements:** Added "The Acoustic Explorer" functionality. Integrated HTML5 `<video>` player, CSS fixes for full width, and JavaScript for click-to-seek functionality from the Plotly graph.
- **Documentation:** Updated `docs/auditory_cognition_guide_template.md` to reflect HDF5-based data storage and updated the CLI commands.
- **Diagnostic Resolution:** Fixed `BrokenPipeError` issues by refining the sanitization process and resolving script-level import conflicts (`UnboundLocalError`).

### November 2026 — `audio_me.sh` removed; the script is the entry point

- **Portability:** `utils/config.py` now anchors `metadata/class_labels_indices.csv` to `__file__` instead of the CWD. That relative path was the only reason the deleted wrapper had to `cd "$HOME/Downloads/GitHub/audioset_tagging_cnn"` — a hard-coded, single-machine path that also fed the `python` invocation, so the script could not run from another clone or user.
- **Defaults moved into `build_parser()`:** `--model_type` defaults to `Cnn14_DecisionLevelMax`; `--checkpoint_path` is optional and resolved by `resolve_checkpoint()` against `DEFAULT_CHECKPOINTS` (the chosen path is echoed, so a batch never silently runs on the wrong weights); GPU is used automatically when present (`--no_cuda`/`--cpu` to force CPU); `--shapash` is a real flag (`launch_shapash()`) instead of an invisible launcher-only trap.
- **Batch mode (`-d/--input_dir`, `--recursive`, `--ext`, plus positional paths):** `collect_inputs()` expands and de-duplicates, sorting lexically for a reproducible, resumable order. The model is loaded **once** per process and reused across files by `load_model_cached()` (keyed by architecture, weights and device), instead of one process, one torch import and one checkpoint read per file. `sound_event_detection()` now returns `'ok'`/`'skipped'`/`'failed'`; per-file exceptions are caught, the batch continues, `cleanup_scratch()` + `plt.close('all')` + `gc.collect()` run between files, an empty output folder left by a failed probe is removed, and the exit code is non-zero if any file failed (130 if interrupted).
- **Temp scratch is PID-tagged:** `scratch_path()` writes `temp_<kind>_<pid>_<name>.<ext>`, and `sweep_stale_scratch()` deletes only leftovers whose owner PID is gone (legacy un-tagged names must be over an hour old). The wrapper's `rm -f "$TMPDIR"/temp_cbr_*` would delete the live intermediate of a concurrently running analysis, and its `read -p "Press Enter"` prompt blocked batch and cron runs forever.
- **Resource report:** `format_usage_line()` replaces `$PREFIX/bin/time -v` (which silently fell back to `/bin/time` on desktop, since `$PREFIX` is Termux-only). It prints wall clock, CPU, peak RSS (`resource.getrusage`) and swap per file plus a total, which is all the old OOM-watch flag was ever used for.
- **Latent bug fixed:** the dashboard's `<video src=...>` used `audio_path`, a *global* that only existed because `__main__` assigned it. In batch mode that global would have pointed at the last file for every dashboard. It now uses the per-run `source_media`.
- **Measured effect of the cache** (4-thread CPU host, 7 s clip): first file 13.1 s, second file 1.5 s — the reuse path skips the ~11.6 s model-load stage. Verified on a mixed `.wav` + `.mp3` folder run from `/tmp` (i.e. not the project root).

### November 2026 — Run report reconciled against `time -v`

A 14-file, 41.4-minute batch (`.webm`/`.mkv`, 48 kHz sources, dashboard + PNG + CSV + JSON, no video) was timed externally with `time -v`. Three defects in the new report surfaced, all now fixed:

- **CPU excluded children.** `time.process_time()` counts the interpreter only, so the report said `cpu 461.9s` where `time -v` measured `491.4 user + 49.2 sys = 540.6s`. The 78.7 s gap was almost exactly the CBR transcodes (measured 5.4 s of CPU per 3-minute file × 14). `cpu_seconds_total()` now sums `os.times()` including `children_*`; the same run reports `80.3s` vs `time`'s `81.3s` (was 15 % low, now <1 %).
- **Swap was system-wide.** `psutil.swap_memory().used` grew from 677 MB to 1318 MB during the batch because of *other* applications, while `time -v` correctly said `Swaps: 0`. `own_swap_mb()` reads `VmSwap` from `/proc/self/status` and the field is omitted when zero, so "we swapped 1.3 GB" can no longer be misread from the log.
- **Startup was invisible.** The batch clock starts in `main()`, after ~4 s of torch/torchaudio imports and the CUDA probe, so a fully skipped rerun printed `wall 0.1s` for a 6 s wait. The `Total` line now adds `since exec`, which tracks `time`'s `Elapsed` to within 0.1 s.

Peak RSS reproduced `time`'s `Maximum resident set size` to the kilobyte throughout (2036 MB vs 2035.6 MB; 1908 MB vs 1907.8 MB), so `resource.getrusage` was already the right source. Throughput on this batch: 41.4 min of audio in 207.7 s of loop time (≈12× realtime, 2.6 CPU-seconds per audio-second including ffmpeg).

Also removed in the same pass: three `DEBUG:` prints per chunk (`Native Chunk Samples`, `Range … Raw Samples Shape`, `Processed Chunk Shape`) that contradicted the terminal-hygiene rule in §13, and the bare `[13/13] Video Rendering` header that printed even when no video was requested (it now reads `— skipped; no video requested`).

## 15. Forensic Temporal Resolution & The "Resolution Bottleneck" (GIGO Warning)

Through extensive stress-testing and artifact inspection (June 2026), a fundamental architectural limit was discovered that renders high-resolution settings (e.g., 100 Hz) largely deceptive for the current pipeline.

### 1. The 3.125 Hz "Thinking Rate"
The primary model, `Cnn14_DecisionLevelMax`, is a 100 Hz "Container" built on a **3.125 Hz Engine**. 
*   **The Culprit:** The model architecture contains 5 sequential pooling layers in the time dimension. 
*   **The Math:** $2 \times 2 \times 2 \times 2 \times 2 = 32$ (downsampling factor). 
*   **The Result:** $100\text{ Hz} / 32 = \mathbf{3.125\text{ Hz}}$. The model only calculates a fresh "thought" every 320ms.

### 2. Deceptive High Resolution (The "Staircase" Effect)
The model uses `nearest` neighbor interpolation to stretch its 3.125 Hz thoughts into a 100 Hz timeline.
*   **The GIGO:** When running at `--ui_fps 100`, the script records 100 frames per second, but **31 out of every 32 frames are identical copies** of the first one.
*   **Visual Impact:** This creates "Minecraft-style" flat plateaus in Plotly and MP4 visualizations.
*   **Resource Waste:** Setting FPS to 100 increases file sizes (HDF5, HTML) by 5-10x and rendering time by 10x, but provides **zero new forensic information**.

### 3. The "Ex Nihilo" Lesson for Future Agents
Future AI agents are strictly forbidden from attempting to "optimize" Plotly or MP4 resolution via FPS flags alone. No amount of "Tactical Bulldogging" can carve resolution *ex nihilo* (out of nothing) when the model itself is the bottleneck.

### 4. How to achieve True High Resolution (Plan)
If forensic-grade temporal precision is required, the current `framewise_output` method must be abandoned in favor of:
*   **Sliding Window SED:** Manually moving a 50ms window across the audio and running a **Global Tagging** model (`Cnn14`) on every step. This is computationally expensive but is the only way to recover sub-100ms "Acoustic DNA."

**Current Recommendation:** `--ui_fps` defaults to **3.125 Hz**, which the code now derives from the model's own `interpolate_ratio` (32 hops per decision) rather than hard-coding a number. That is exactly one master row per fresh decision, so nothing is duplicated and nothing straddles. Every requested `--ui_fps` is snapped **down** to a whole multiple of the decision rate (5 → 3.125, 1 → 1.0417); asking for more than 3.125 cannot add information, it only duplicates rows. Measured on a 10 h 45 m file: 193,774 rows at 5 Hz vs 121,108 at 3.125 Hz (62.5 %), and only 0.99 % of the 5 Hz rows were bit-identical to their predecessor — the 97 % duplication exists at the model's 100 Hz output, not in the stored grid.

### 5. What the stored grid actually is now (measured 2026-12-07, v6.17.0)

The 10 h 45 m file re-ran at 3.125 Hz and the resulting `full_event_log.h5` was probed row by row:

```
framewise_output (121083, 527)   effective_ui_fps 3.125
timestamps step median 0.3203 s
bit-identical to previous row: 0.18 %
distinct rows               : 120,867  (99.82 %)
```

Two conclusions:

*   **Every stored row is a genuine, fresh decision.** The 0.18 % repeats are coincidental saturation, not interpolation copies — max-pooling a 32-row block of identical values returns that value unchanged, so no blend is introduced. The grid is now literally the model's thought sequence, 0.3203 s apart.
*   **The "store only the 3 % that differ" idea is closed.** It was the right instinct aimed one axis too early: the duplicates never reached the file (they die inside the chunk, where 100 Hz is reduced to 5 Hz / 3.125 Hz before writing). Once aligned to whole decisions there is nothing left to strip — 99.82 % of rows are unique. Further compression must come from *pixels* (see §12), not from deduplication.

Consequence for consumers: the stored grid grew *more* honest, not *more* sparse. The dashboard's problem is that it draws all 121,083 honest rows into a 1,200 px canvas, which is why its HTML is 656 MB.

## Branching & Experimental Strategy

- **`master`**: Contains the stable, "traditional" implementation: HDF5 visualization persistence, mandatory CBR MP3 re-encoding, and `torchcodec`-based sample-accurate chunked decoding.
- **`test-torchcodec`**: Used for experimental prototyping of high-risk refactors. Do not use this for production analysis until merged into master.

Tips & Environment Hacks:

* For 'undefined symbol: torch_library_impl' or 'NotImplementedError':
  Run: pip install -U torch torchaudio torchcodec --extra-index-url https://download.pytorch.org/whl/cpu
* All input audio files are pre-processed to CBR MP3 to ensure consistent seekability and prevent decoder drift issues. The transcode is transient (system temp, deleted after the run); it is skipped when neither inference nor a video render is requested.
* If Torchcodec errors (e.g., 'libnvrtc.so.13 not found'), simply remove it:
  Run: pip uninstall torchcodec  (The script will safely fallback to FFmpeg)

## 16. Termux Environment Incompatibility (July 2026; inference stack resolved by 2026-12)

- **Issue (historical):** The upgrade to Python 3.14.6 in Termux created a dependency deadlock for older `numba`/`llvmlite` packages.
- **Symptom:** `numba` fails with `ValueError: unknown attr 'captures(none)'` in `llvmlite` and C++ compilation failures (`undeclared identifier 'call_cfunc'`) in `numba/_dispatcher.cpp` during source builds.
- **Root Cause:** Deep ABI incompatibility between the Termux-provided `apt` packages (pinned to older CPython/LLVM APIs) and the CPython 3.14 interpreter.
- **Current Status (2026-12-29):** The **core `audioset_tagging_cnn` inference stack works on Python 3.14.6** with Torch 2.15.0 / Torchaudio 2.11.1 / Torchcodec 0.17.0 — verified end-to-end on the Termux device (see §11's 2026-12-29 note). Only optional `numba`-dependent extras (and other apt-pinned packages) remain affected; install those in a 3.13 venv or Debian Proot if needed.

## 17. Pipeline Stages, Thresholds & Transient Audio (v6.14)

- **Stages are named, not numbered.** The script defines a `STAGES` list (`setup`, `idempotency`, `model`, `sanitize`, `cfr`, `probe`, `inference`, `aggregate`, `eventogram`, `dashboard`, `summary`, `delta`, `render`) and prints `[n/N] Label` banners. The old phase numbers encoded history (there was no Phase 1, and the dashboard ran as "Phase 12" before 10 and 11); reordering a stage is now a one-line edit. Quote the stage *name* when reporting a broken run.
- **Thresholds live in one dict.** `THRESHOLDS` at the top of the script holds the significance gates for the PNG (`eventogram_top_k`), CSV (`csv_include_peak`, `csv_onset`, `csv_offset`, `csv_min_seconds`, `csv_top_per_class`), delta JSON (`delta_include_prob`) and dashboard (`dashboard_visible_peak`, `hover_floor`, `hover_rows`). The dashboard receives the dict as JSON, so HTML, CSV and JSON cannot drift apart. Keys are named by role, not value: two consumers that share 0.05 today are separate decisions.
- **The sanitized audio is transient, not an artifact.** The CBR MP3 is written to the system temp directory and deleted at the end of the run; nothing is cached between runs. The transcode takes seconds, so a stored copy would only waste space. Scratch intermediates (CBR MP3, CFR video, recovery file) are registered and deleted at exit, so a crash cannot leave them behind.
- **A trailing event is now closed.** A sound block still open at the last frame is written to `summary_events.csv`; it used to be dropped silently.

### December 2026 — v6.16.0: aliases, symlinks, and a legend a human can use

- **`audio_tag.py` (the repo-root symlink to this script) now runs.** See *Symlinks and aliases (v6.16.0)* above. The `ModuleNotFoundError: No module named 'utilities'` in the report was the whole story: `os.path.dirname(__file__)` is the *link's* directory, and `../utils` from the repo root is one level above the repo. Verified from the repo root, from `/tmp` via the alias, and on a 6-second clip: `python3 audio_tag.py --help` and a full run both work.
- **Dashboard legend sorted alphabetically** (`casefold()`, so "air conditioning" files under A, with a stable tiebreak on the raw label). 527 traces in AudioSet index order made the legend a taxonomy wall; the screenshot that prompted this shows six columns of links with no findable order. Colour assignment follows the sorted order, so a class keeps one colour within a dashboard, and the Python-side sort keeps reruns byte-identical.
- **Tested:** flat scan of a folder holding a file alias, an extension-less alias (`current -> rec001.wav`) and a linked directory; `--recursive` through a linked directory with a deliberate link loop (`media/loop -> ../batch`), which the visited-set stops; dedup of one target reached by three spellings; artefacts written as `alias_tone.wav_<ckpt>_audioset_tagging_cnn/` next to the alias; and an immediate rerun taking the `✅ Skipping …` path in 0.3 s.

### December 2026 — v6.17.0: the master grid is the model's decision clock

- **The change, in three lines.** `--ui_fps` became a `float` defaulting to **3.125**, and the pooling factor is snapped to a whole multiple of the model's own `interpolate_ratio` (read off the model object, 32 for `Cnn14_DecisionLevelMax`):

  ```python
  ratio = max(1, int(getattr(model, 'interpolate_ratio', 1)))
  ui_downsample = max(1, round(inference_fps / ui_fps / ratio)) * ratio
  effective_ui_fps = inference_fps / ui_downsample
  ```

  Net effect on the file: **13 insertions, 14 deletions** — one line shorter, as requested. `getattr(None, …, 1)` covers the skip-inference path, where no model is loaded and the rate is later restored from the HDF5 attribute.
- **Why it was wrong before.** The old code derived the factor from the hop rate only (`100 / 5 = 20`), which is 1.6 model decisions per row. 20 does not divide 32, so every 5 Hz column was a max across a decision boundary: the *values* were real but their *timestamps* carried 200 ms of fake precision against a 320 ms model clock.
- **Verified on a 12 s slice:** 38 rows for 12.16 s at 3.125 Hz, `stft_viz (513, 38)` and `framewise_output (38, 527)` 1:1 aligned, all five artifacts written, peak RSS 1,247 MB. Then the full 4-file batch — see §11 for the timings and the memory story, and §15.5 for what the stored grid now contains.
- **Result on the 10 h 45 m file:** 121,083 rows instead of 193,774 (−37.5 %), HDF5 674 MB → 505 MB, 53.8 min wall (12.0x realtime), and **no OOM** — but at 5,499 MB peak and only ~190 MB of margin against `earlyoom`. It was a near miss, not a fix: the dashboard, not the PNG, is now the peak.
- **Surprises worth remembering (all recorded, none fixed yet):**
  - The dashboard HTML is **656 MB** — 1.3x the HDF5 — because 527 traces × 121,083 points is ~15x more than a browser canvas can use. §12 now carries the measured case for the 8,000-column visual cap (~42 MB).
  - `peak RSS` and `swapped out` in the per-file report are process-wide high-water marks, so a 2-minute file prints the same 5,499 MB as the 10-hour one. Only the batch total is trustworthy.
  - `Final analysis duration: 38746.56s` vs the file's 38,711.84 s: the last padded 3-minute chunk adds ~110 phantom rows (≈35 s, 0.09 %), and `timestamps` ends 0.8 s past the audio.
  - Two files logged `[mp3float] Header missing / Error while decoding stream` during the Sanitary Gate and still completed: ffmpeg recovered, exit status 0, and the CBR transcode was valid. Non-fatal, but worth knowing it appears in a healthy run.
- **Content sanity check** (not a bug, just what a quiet 10 h recording looks like): only **3.2 %** of rows have any class above 0.5 and 33.8 % above 0.05. `Speech` peaks at 0.859 and holds >0.5 for 3.1 % of rows (≈20 min); `Thunder`/`Rain` reach 0.78–0.82 but for ~0.1 % of rows — the §5 "wind / cable friction / handling noise" signature, not weather. 625 CSV events ≈ one per 62 s.
- **Pending (tomorrow's work, in value order):** (1) visual cap for the dashboard; (2) per-file RSS/swap reporting; (3) trim the padded tail.

## 18. Fresh sandbox / blocked network (measured 2026-12-29)

One CPU-only cloud sandbox (Linux, Python 3.13, torch 2.16.0, 2 cores) could not
reach Zenodo, `huggingface.co`, the PyTorch CPU wheel index, or the GitHub API.
The recipe below worked there. Network rules differ per sandbox — the only
sandbox-specific fact is *which* hosts were blocked, so treat the rest as portable.

**Weights.** Fetch the GitHub release asset first: same bytes as Zenodo and far more
reachable. `-o` is required because the asset carries a different filename, and
`--fail` is not optional — without it a mistyped URL saves the 9-byte "Not Found"
reply as if it were the model (this happened in the session).

```
curl -L --fail -o 'Cnn14_DecisionLevelMax_mAP=0.385.pth' \
  https://github.com/Blueturboguy07/publikclip/releases/download/models-v1/panns_cnn14_decisionlevelmax.pth
echo 'dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142  Cnn14_DecisionLevelMax_mAP=0.385.pth' | sha256sum -c
```

Stop on mismatch: the mirror is third-party and the checksum is the only thing
making it safe. The publisher's own copy is Zenodo record 3987831 — official, but
the first thing a restricted network blocks. Put the file in the repository root;
`CHECKPOINT_DIRS` searches there first and `.gitignore` keeps `*.pth` out of commits.

**Torch.** Use a lean CPU-only build; plain `pip install torch` from PyPI drags in
several GB of CUDA libraries. `--cpu` forces CPU at run time.

**Measured there:** a 10 min 19 s MP3 took **27 s on 2 cores, ~2 GiB peak RSS**.

### Checkpoint format vs torch version

Old PANNs `.pth` files are bare pickles (pre-1.6 container). Measured on the same
tiny old-format file, with no override variable set:

| `torch.load` on an old-format file | torch 2.14.0 | torch 2.16.0 |
|---|---|---|
| default | loads | `pickle.UnpicklingError` |
| `weights_only=True` | loads | `pickle.UnpicklingError` |

So the failure boundary is **2.16, not 2.6**: 2.6 only made `weights_only=True` the
default; rejecting old-format files came with 2.16 (listed there under
backwards-incompatible changes). `load_checkpoint()` in `pytorch/pytorch_utils.py`
inspects the container and passes `weights_only=False` for a legacy pickle, so it
behaves the same on every version — and the corollary is that on ≤ 2.15
`weights_only=True` was never protecting you from a legacy file anyway.

## 19. Guide v3.4.0 — field notes from an external cloud run (2026-12-29)

An external cloud agent (one CPU core, restricted network, fresh eyes on the artifacts)
ran the full pipeline on a 4-minute music clip after downloading the checkpoint via the
GitHub-release mirror in §18. Reading its own output produced five guide fixes:

- **Floor wording corrected (fact #1).** `csv_include_peak` (0.02) gates a *class* on its
  file-wide peak, while blocks form at `csv_onset`/`csv_offset` (0.01). A listed class can
  therefore export rows whose own peak sits between 0.01 and 0.02 — 11 of the clip's 83
  rows did. The old "anything below never appears" conflated the two thresholds.
- **Top-3-blocks warning moved beside the summary recipe**, not only in *Five facts*.
- **0.30-summary expectation + off-ramp.** It kept 3 of 83 rows on the song (full-length
  Music bed, one speech blip, one Singing block at 0.33); the guide now says a sparse 0.30
  summary is normal on music/bed audio and points to forensic mode / HDF5.
- **New bed-class recipe** (`full_event_log.h5` windowed mean of `Singing` etc.): a
  sustained ~0.11 over minutes is real evidence and exposed the instrumental break even
  though no frame reached 0.30.
- **Snippet/path fixes.** HDF5 labels are plain display names (no index prefix), so the
  old `split(', ', 1)[-1]` truncated comma-bearing names; the appendix's hard-coded
  `~/Downloads/GitHub/...` paths became `<REPO>`.

## 20. End-to-end test on the bundled R9 clip (2026-12-29)

Ran the two media files shipped in `resources/` (`R9_ZSCveAHg_7s.wav` and
`R9_ZSCveAHg_7s.mp3`) in one batch on a 4-thread AMD EPYC 7763 container.
`peakperf -r 3` (Zen 3 AVX2, 4 threads) measured **201.6 ± 1.7 GFLOP/s**.

- **Environment setup needed three fixes:** `matplotlib` and `pandas` were missing,
  and the existing `torchaudio 2.11.1` / `torchcodec 1.0.0` wheels were CUDA-linked
  (`libcudart.so.13` / `libnvrtc.so.13` missing) while torch was CPU-only. The §18
  tip fixed it: `pip install -U torch torchaudio torchcodec --extra-index-url
  https://download.pytorch.org/whl/cpu`; weights from the §18 mirror matched SHA-256.
- **Bug found and fixed (v6.18.1):** output folders used `media_stem()` (extension
  stripped), so the wav and mp3 shared `R9_ZSCveAHg_7s_<ckpt>_audioset_tagging_cnn/`.
  The wav ran, then the mp3 was reported `✅ Skipping` in 0.3s — its artifacts
  silently belonged to the wav. `output_dir_for()` now uses the full basename
  including extension (`R9_ZSCveAHg_7s.wav_<ckpt>_audioset_tagging_cnn/`);
  `media_stem()` remains for titles, video basenames and scratch names.
- **Post-fix cold batch (all five artifacts):** wav 3.1 s wall, mp3 1.6 s wall, 4.8 s
  loop total / 8.2 s process since exec, 7.96 s user + 1.70 s sys, 117 % CPU, peak
  RSS 1,167,672 KB, 0 swaps. Immediate rerun: both `skipped` in 0.2 s each (0.5 s
  total, 430 MB RSS).
- **Artifacts verified:** 7.04 s → 22 rows at 3.125 Hz, `stft_viz (513, 22)`,
  `framewise_output (22, 527)`; guide copied at v3.4.0; CSV 12–13 lines (includes a
  0.0126-peak row — confirms the corrected floor wording in §19); HTML 4.7 MB.
  Top class `Speech` peaks 0.83 (wav) / 0.84 (mp3).

## 21. Live microphone monitor (`pytorch/audioset_tagging_cnn_live.py`)

A small companion to the batch script for live sound-event graphs. It reuses
`resolve_checkpoint()`, `load_model_cached()`, `config.labels` and the same
3.125 Hz max-pooled decision clock, but writes no HDF5/PNG/Plotly/CSV/JSON
artifacts.

```bash
# Microphone, no flags: termux-microphone-record on Termux, otherwise pw-record /
# parec / arecord. Captures at the model's 32 kHz. It prints the graph URL;
# open that in a browser yourself.
python3 pytorch/audioset_tagging_cnn_live.py

# WAV/PCM stream over a FIFO (preferred when you have a streaming recorder):
mkfifo /tmp/mic.wav
<streaming-recorder> /tmp/mic.wav &
python3 pytorch/audioset_tagging_cnn_live.py --input /tmp/mic.wav

# Termux fallback (segmented AAC via termux-microphone-record; tiny gaps).
# Chosen automatically on Termux; force it only if detection guesses wrong:
python3 pytorch/audioset_tagging_cnn_live.py --termux-mic

# Replay any media file through the live pipeline at real time:
python3 pytorch/audioset_tagging_cnn_live.py --replay resources/R9_ZSCveAHg_7s.wav
```

- **Inputs:** `--input` accepts a FIFO (WAV auto-detected, or raw PCM with
  `--input-format`/`--input-rate`/`--input-channels`) or a growing WAV file;
  `--cmd` pipes a command's stdout through the same decoder; `--termux-mic`
  records 3 s segments with `termux-microphone-record -q`, waits for the MP4
  `moov` atom to be finalised before ffmpeg decodes each one (not sample-
  continuous), and retries a failed decode briefly.
- **No source flag needed (2026-12-29):** the microphone picks itself —
  `termux-microphone-record` on Termux (`$PREFIX` contains `com.termux`),
  otherwise the first of `pw-record` (PipeWire), `parec` (PulseAudio),
  `arecord` (ALSA). Capture defaults to the model's **32 kHz**, not the device's
  48 kHz: the old default ran `torchaudio.functional.resample` on every window
  for nothing. `--input-format auto` now treats a headerless stream as raw
  `s16le`; before this, a raw `--cmd`/`--input` under the default format died
  with `unsupported PCM format: auto`, because only `--termux-mic` ever fed it
  raw bytes. Prefer `pw-record`: `parec` buffers ~64 KiB, so a
  `timeout … | wc -c` probe reads as silence even when it works.
- **Inference:** a 2.56 s rolling window (8 decisions) is resampled to 32 kHz
  and run every 0.32 s. The engine max-pools each 32-frame block like the batch
  script, withholds one trailing decision as future context, waits for the
  first full window before emitting, and drops stale decisions when inference
  is slower than real time. Segmented Termux bursts get a segment-sized lag
  budget so their first decisions are drained instead of skipped. Output trails
  live audio by ~0.6–1.0 s.
- **Graph:** a tiny stdlib HTTP server (default `127.0.0.1:8787`, `/` canvas
  page, `/updates` JSON polled at 4 Hz) shows the latest top classes plus a
  scrolling heatmap of the last `--history` seconds. No external JS/Plotly or
  matplotlib interactive window; you open the printed URL yourself.
- **Exit codes:** capture/ffmpeg errors return 1; Ctrl+C stops cleanly.
  Verified locally on the R9 replay (20 reliable interior decisions, matching
  direct model rows), a WAV FIFO, a raw PCM FIFO, a growing WAV, and a
  headless-Chrome check of `/updates` plus the live page DOM.
