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
3. **Chunked Processing:** To handle long audio files without running out of memory, the script processes the audio in 30-second chunks (180 s before v6.19.0). It iterates through the waveform, feeding each chunk to the model.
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
- **Memory Management:** The use of 30-second chunks for inference (shortened from 3 minutes in v6.19.0) bounds the model's peak working memory on RAM-limited devices such as Android/Termux phones, allowing very large files to be processed without running out of RAM. Visualization is also bounded (v6.20.0): the static eventogram PNG max-pools its plot data to two columns per figure pixel instead of making Matplotlib resample a full 513×73,696 array, and the interactive Plotly dashboard is written to disk one class at a time rather than holding every class as Python floats.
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

## 11. Performance Baseline 

On an 8-core CPU system (Ubuntu), the optimized pipeline achieves:

- **Throughput:** ~20x real-time speed (8.6 hours of audio analyzed in <26 minutes).
- **RAM Footprint:** Constant 3.2 GB Max RSS (No swapping).

On Android/Termux (aarch64) with the `master` stable branch (CBR MP3 + HDF5 Visualization):

- **Throughput:** ~3.2x real-time speed (1.5 hours of audio analyzed in ~26 minutes).
- **RAM Footprint:** ~3.8 GB Peak RSS (Comfortably within 5.7 GB RAM limit).
- **Stability:** CBR pre-encoding + HDF5 persistence eliminates decoder-drift and 'libmpg123' sync errors on long-form (1h+) media.


### Termux current measurement (

- **Total: wall 66.4 s | since exec 86.0 s | cpu 106.3 s | peak RSS 2905 MB | ram free 2165 MB** (1.86x real-time for the artifact-heavy short-file pipeline; the short clip pays the CBR transcode/model-load overhead that long-file throughput hides).
- **Proot Debian vs native Termux:** now only **~5–10% faster in Proot** (Debian's OpenMP setup is the remaining edge), not the ~2x gap measured earlier. The old Proot table/H1–H4 hypotheses below are kept as history from the older wheels; do not use them to predict current Termux performance or to justify avoiding native Termux.
- **h5py warning:** HDF5 2.3.1 is loaded against an h5py built for 2.2.0 (`UserWarning`); non-fatal in this run.
- **Native mic output:** `termux-microphone-record` defaults to 8 kHz mono AAC 12.2 kb/s and an unfinished MP4/M4A while recording (no `moov`/audio stream visible until finalised). For analysis pass `-r 48000 -b 192 -c 1`; for live capture use a WAV/PCM stream/FIFO (or the segmented fallback in `pytorch/audioset_tagging_cnn_live.py`).


- **Peak RSS 5,499 MB** (`time -v`: 5,630,872 KB), `Swaps: 0`, exit 0. 215 chunks for the 10 h 45 m file, 15 s each.
- **It was a near miss, not a comfortable pass.** `earlyoom` fires at 10 % of RAM (785 MB); the lowest `MemAvailable` during the run was **977 MB** — about 190 MB of margin. The earlier failures on the same file died at 3,705 MB RSS because the desktop was holding ~2.6 GB more. **Peak RSS is therefore not a constant of the pipeline, it is a budget**: the same job that is killed at 3.7 GB on a busy desktop completes at 5.5 GB on an empty one.
- **The peak stage moved.** At 5 Hz the wall was the Static Eventogram (`stft_viz` + `np.log` copy + Agg raster ≈ 1.2 GB of arrays). At 3.125 Hz the PNG fits comfortably and the peak is the **Plotly dashboard**: 63.8 M floats in Python lists (≈2.0 GB) + `json.dumps` string (0.66 GB) + the f-string copy (0.66 GB) + ~2 GB baseline ≈ 5.4 GB.
- **The per-file report lines are process-wide, not per-file.** `ru_maxrss` is a high-water mark that never falls, so all four files print `peak RSS 5499 MB` (including the 2-minute one), and `swapped out 515 → 160 → 147 → 139 MB` is `VmSwap` *at report time* as pages are swapped back in. Only the batch total is trustworthy. Fix planned.




## 12. Plotly Dashboard: The "Staircase" Bug Post-Mortem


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

### 4. Expected Impact

- **RAM Scaling:** Transition from **O(n)** (linear growth) to **O(1)** (constant footprint) for the visual consumers.
- **Stability:** Analyzing a 10,000-hour file will consume the same amount of RAM as a 10-minute file, and produce a dashboard of the same size.
- **Infinite Analysis:** Enables "Forever Recorders" to be analyzed in a single pass on 8GB machines without ever triggering a Swap-storm.

## 13. Operational Insights & Cross-Tool Integration (2026 Update)

### 1. High-Resolution Inference Safety

Contrary to standard research scripts, running `pytorch/audioset_tagging_cnn_inference_6.py` (v6.13.x) on full tracks is **not "scary"** for system resources or terminal context. 


### 3. Environment & Dependency Hacks

- **The Numba/Coverage Conflict:** Some environments (Ubuntu 24.04+) have a version clash between `numba` and `python3-coverage`. If `AttributeError: module 'coverage.types' has no attribute 'Tracer'` occurs, **uninstall the system coverage package** (`sudo apt remove python3-coverage`).
- **The "Hollow" Torchaudio:** If `AttributeError: module 'torchaudio' has no attribute 'info'` occurs, it indicates a binary mismatch (often after a `whisperx` update). The script now detects this and recommends a clean reinstall of `torch` and `torchaudio` via the `--extra-index-url` provided in the "Tips" section.

### 4. Forensic Complement: Essentia

While PANNs excel at identifying the **"Physical Reality"** (e.g., specific instruments, textures, or "Acoustic Metaphors"), it does not track musical grammar like Tempo or Key. To achieve a complete "Acoustic Archeology" profile, integrate **Essentia**:

## Branching & Experimental Strategy

- **`master`**: Contains the stable, "traditional" implementation: HDF5 visualization persistence, mandatory CBR MP3 re-encoding, and `torchcodec`-based sample-accurate chunked decoding.
- **`test-torchcodec`**: Used for experimental prototyping of high-risk refactors. Do not use this for production analysis until merged into master.

Tips & Environment Hacks:

* For 'undefined symbol: torch_library_impl' or 'NotImplementedError':
  Run: pip install -U torch torchaudio torchcodec --extra-index-url https://download.pytorch.org/whl/cpu
* All input audio files are pre-processed to CBR MP3 to ensure consistent seekability and prevent decoder drift issues. The transcode is transient (system temp, deleted after the run); it is skipped when neither inference nor a video render is requested.
* If Torchcodec errors (e.g., 'libnvrtc.so.13 not found'), simply remove it:
  Run: pip uninstall torchcodec  (The script will safely fallback to FFmpeg)

## 17. Pipeline Stages, Thresholds & Transient Audio (v6.14)

- **Stages are named, not numbered.** The script defines a `STAGES` list (`setup`, `idempotency`, `model`, `sanitize`, `cfr`, `probe`, `inference`, `aggregate`, `eventogram`, `dashboard`, `summary`, `delta`, `render`) and prints `[n/N] Label` banners. The old phase numbers encoded history (there was no Phase 1, and the dashboard ran as "Phase 12" before 10 and 11); reordering a stage is now a one-line edit. Quote the stage *name* when reporting a broken run.
- **Thresholds live in one dict.** `THRESHOLDS` at the top of the script holds the significance gates for the PNG (`eventogram_top_k`), CSV (`csv_include_peak`, `csv_onset`, `csv_offset`, `csv_min_seconds`, `csv_top_per_class`), delta JSON (`delta_include_prob`) and dashboard (`dashboard_visible_peak`, `hover_floor`, `hover_rows`). The dashboard receives the dict as JSON, so HTML, CSV and JSON cannot drift apart. Keys are named by role, not value: two consumers that share 0.05 today are separate decisions.
- **The sanitized audio is transient, not an artifact.** The CBR MP3 is written to the system temp directory and deleted at the end of the run; nothing is cached between runs. The transcode takes seconds, so a stored copy would only waste space. Scratch intermediates (CBR MP3, CFR video, recovery file) are registered and deleted at exit, so a crash cannot leave them behind.
- **A trailing event is now closed.** A sound block still open at the last frame is written to `summary_events.csv`; it used to be dropped silently.

### December 2026 — v6.16.0: aliases, symlinks, and a legend a human can use

- **`audio_tag.py` (the repo-root symlink to this script) now runs.** See *Symlinks and aliases (v6.16.0)* above. The `ModuleNotFoundError: No module named 'utilities'` in the report was the whole story: `os.path.dirname(__file__)` is the *link's* directory, and `../utils` from the repo root is one level above the repo. Verified from the repo root, from `/tmp` via the alias, and on a 6-second clip: `python3 audio_tag.py --help` and a full run both work.
- **Dashboard legend sorted alphabetically** (`casefold()`, so "air conditioning" files under A, with a stable tiebreak on the raw label). 527 traces in AudioSet index order made the legend a taxonomy wall; the screenshot that prompted this shows six columns of links with no findable order. Colour assignment follows the sorted order, so a class keeps one colour within a dashboard, and the Python-side sort keeps reruns byte-identical.
- **Tested:** flat scan of a folder holding a file alias, an extension-less alias (`current -> rec001.wav`) and a linked directory; `--recursive` through a linked directory with a deliberate link loop (`media/loop -> ../batch`), which the visited-set stops; dedup of one target reached by three spellings; artefacts written as `alias_tone.wav_<ckpt>_audioset_tagging_cnn/` next to the alias; and an immediate rerun taking the `✅ Skipping …` path in 0.3 s.
board; (2) per-file RSS/swap reporting; (3) trim the padded tail.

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


## 21. Live microphone monitor (`pytorch/audioset_tagging_cnn_live.py`)

A small companion to the batch script for live sound-event graphs. It reuses
`resolve_checkpoint()`, `load_model_cached()`, `config.labels` and the same
3.125 Hz max-pooled decision clock, but writes no HDF5/PNG/Plotly/CSV/JSON
artifacts.

