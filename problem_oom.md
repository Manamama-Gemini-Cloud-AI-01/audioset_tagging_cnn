OOMs: 

```
zezen@zezen-HP-Pavilion-x360-Convertible:~/Downloads/GitHub/manamama-deepseek-digital-garden$ cd ..
zezen@zezen-HP-Pavilion-x360-Convertible:~/Downloads/GitHub$ cd audioset_tagging_cnn/
zezen@zezen-HP-Pavilion-x360-Convertible:~/Downloads/GitHub/audioset_tagging_cnn$ python audio_tag.py "/mnt/HP_P7_Data/Audio/Standard Recordings"
2026-12-07 12:58:47 zezen-HP-Pavilion-x360-Convertible numexpr.utils[877589] INFO NumExpr defaulting to 4 threads.
Eventogrammer, version 6.16.0
Adaptation of: https://github.com/qiuqiangkong/audioset_tagging_cnn
Recent Material Changes:
* Symlinks and aliases work: `python audio_tag.py` (a repo-root alias) no longer
  dies on imports; recursive scans follow linked folders; artifacts land next to
  the alias you typed.
* Dashboard legend is alphabetical, not AudioSet index order — 527 classes are
  now actually findable.
* audio_me.sh is gone. This script is the entry point: no `cd`, no wrapper,
  no hard-coded $HOME path. Defaults for model type, checkpoint and device.
* Folders are first-class: -d DIR [--recursive]. The model is loaded once and
  reused for every file; one file failing no longer stops the batch.
* One master grid (--ui_fps) feeds the HDF5, PNG, dashboard, CSV and JSON.
* Significance thresholds live in one THRESHOLDS dict, injected into the dashboard
  so the HTML, CSV and JSON gates cannot drift apart.
* The sanitized CBR MP3 is written to the system temp dir and deleted after the
  run; a rerun that skips inference and video skips the transcode entirely.
* Pipeline stages are named (see STAGES) and logged as [n/N] banners.

Note on the models:
* Cnn14_DecisionLevelMax (Sound Event Detection): Uses Decision-level pooling to maintain
  time resolution. Essential for generating Eventograms and high-res HDF5 logs.
* Other models: Best for global audio tagging (use the '--mode audio_tagging').

Performance & Stability:
* Processing ratio: ~15s audio per 1s CPU time for long files with no viz;
  short tracks with every artifact (PNG+HTML+CSV+JSON) land near 5s per 1s CPU,
  because the per-file CBR transcode (~5s CPU) then dominates.
* Platform Gap: works ~1.7x faster in Prooted Debian than in Termux (Eigen BLAS).
* Batch runs report wall clock, CPU and peak RSS per file at the end.

Split Suggestion:
If the file is too long, use FFmpeg to segment it first:
mkdir split_input_media && cd split_input_media && \
ffmpeg -i INPUT -c copy -f segment -segment_time 1200 output_%03d.mp4
python3 pytorch/audioset_tagging_cnn_inference_6.py -d split_input_media --dynamic_eventogram

Tips & Environment Hacks:
* For 'undefined symbol' (e.g. torch_from_blob), 'Invalid argument' crashes, or SIGABRT:
  Root Cause: ABI Collision. You likely have a mix of 'apt' (Debian) and 'pip' (Official) Torch packages.
  The C++ backend becomes a 'hollow shell'—importing the Python part works, but touching the C++ core kills the process.
  Fix: Uninstall ALL apt versions and 'pip install -U' the whole stack together to ensure binary alignment:
  Run: pip install -U torch torchaudio torchcodec --extra-index-url https://download.pytorch.org/whl/cpu
* If Torchcodec errors (e.g., 'libnvrtc.so.13 not found'):
  Root Cause: CUDA Ghosting. Standard wheels link to NVIDIA libraries.
  Fix: 'pip uninstall torchcodec' . Use the --extra-index-url above to force CPU-only binaries: 'pip install --upgrade torchcodec --extra-index-url https://download.pytorch.org/whl/cpu'. Or downgrade to match versions, use: 'pip index versions torchcodec' to match. 
* If you see 'NotImplementedError: sys.platform = android' after an update:
  Edit: /data/data/com.termux/files/usr/lib/python3.12/site-packages/torchaudio/_internally_replaced_utils.py
  Change 'if sys.platform == "linux":' to 'if sys.platform == "android":'
* If some coverage numba error: do 'apt remove python3-coverage'. Be careful with the below python modules if they have parallel apt based install versions, use one or the other then: 'python -m pip install torch torchaudio torchcodec --upgrade --extra-index-url https://download.pytorch.org/whl/cpu ' : do check these against their apt versions. For anything torch or torchcodec related: sudo apt install libpython3.* to avoid .so file linkage problems
* If: 'LibsndfileError: File contains data in an unimplemented format', then 'git clone https://github.com/libsndfile/libsndfile.git' and install it in e.g. Termux. Or run in Proot.

Dependency Versions:
Torch: 2.14.1+cpu
Torchaudio: 2.11.0+cpu
Torchcodec: 0.17.0+cpu

Model Type: Cnn14_DecisionLevelMax
Checkpoint: /home/zezen/Downloads/GitHub/audioset_tagging_cnn/Cnn14_DecisionLevelMax_mAP=0.385.pth
Device: cpu  (no CUDA device detected)
Batch: 4 file(s); the model is loaded once and reused.

========================================================================
[1/4] /mnt/HP_P7_Data/Audio/Standard Recordings/2026-07-14 08.49.26.mp3
========================================================================

[1/13] Setup & Environment
Using device: cpu
Using CPU.

[2/13] Idempotency Check

[3/13] Model Loading

[4/13] Media Integrity & Recovery (Sanitary Gate)
🎬  Re-encoding input to CBR MP3 for stability of the chunk seeking...

[5/13] VFR Check & Constant Frame Rate

[6/13] Metadata Probe
⏲  🗃️  File duration: 10:45:11

[7/13] Chunked Model Inference
📊  Starting decoupled inference in 3.0m chunks. (RAM Avail: 1307 MB)
    Native SR: 16000 Hz | Inference SR: 32000 Hz
Chunk at 0m finished. (RAM Avail: 1500 MB)
Chunk at 3m finished. (RAM Avail: 1516 MB)
Chunk at 6m finished. (RAM Avail: 1491 MB)
Chunk at 9m finished. (RAM Avail: 1524 MB)
Chunk at 12m finished. (RAM Avail: 1526 MB)
Chunk at 15m finished. (RAM Avail: 1452 MB)
Chunk at 18m finished. (RAM Avail: 1544 MB)
Chunk at 21m finished. (RAM Avail: 1541 MB)
Chunk at 24m finished. (RAM Avail: 1539 MB)
Chunk at 27m finished. (RAM Avail: 1504 MB)
Chunk at 30m finished. (RAM Avail: 1480 MB)
Chunk at 33m finished. (RAM Avail: 1504 MB)
Chunk at 36m finished. (RAM Avail: 1495 MB)
Chunk at 39m finished. (RAM Avail: 1556 MB)
Chunk at 42m finished. (RAM Avail: 1539 MB)
Chunk at 45m finished. (RAM Avail: 1586 MB)
Chunk at 48m finished. (RAM Avail: 1572 MB)
Chunk at 51m finished. (RAM Avail: 1593 MB)
Chunk at 54m finished. (RAM Avail: 1579 MB)
Chunk at 57m finished. (RAM Avail: 1513 MB)
Chunk at 60m finished. (RAM Avail: 1532 MB)
Chunk at 63m finished. (RAM Avail: 1526 MB)
Chunk at 66m finished. (RAM Avail: 1567 MB)
Chunk at 69m finished. (RAM Avail: 1552 MB)
Chunk at 72m finished. (RAM Avail: 1553 MB)
Chunk at 75m finished. (RAM Avail: 1583 MB)
Chunk at 78m finished. (RAM Avail: 1556 MB)
Chunk at 81m finished. (RAM Avail: 1574 MB)
Chunk at 84m finished. (RAM Avail: 1537 MB)
Chunk at 87m finished. (RAM Avail: 1536 MB)
Chunk at 90m finished. (RAM Avail: 1566 MB)
Chunk at 93m finished. (RAM Avail: 1569 MB)
Chunk at 96m finished. (RAM Avail: 1534 MB)
Chunk at 99m finished. (RAM Avail: 1513 MB)
Chunk at 102m finished. (RAM Avail: 1483 MB)
Chunk at 105m finished. (RAM Avail: 1479 MB)
Chunk at 108m finished. (RAM Avail: 1573 MB)
Chunk at 111m finished. (RAM Avail: 1557 MB)
Chunk at 114m finished. (RAM Avail: 1555 MB)
Chunk at 117m finished. (RAM Avail: 1598 MB)
Chunk at 120m finished. (RAM Avail: 1573 MB)
Chunk at 123m finished. (RAM Avail: 1576 MB)
Chunk at 126m finished. (RAM Avail: 1561 MB)
Chunk at 129m finished. (RAM Avail: 1569 MB)
Chunk at 132m finished. (RAM Avail: 1563 MB)
Chunk at 135m finished. (RAM Avail: 1551 MB)
Chunk at 138m finished. (RAM Avail: 1577 MB)
Chunk at 141m finished. (RAM Avail: 1550 MB)
Chunk at 144m finished. (RAM Avail: 1587 MB)
Chunk at 147m finished. (RAM Avail: 1593 MB)
Chunk at 150m finished. (RAM Avail: 1576 MB)
Chunk at 153m finished. (RAM Avail: 1531 MB)
Chunk at 156m finished. (RAM Avail: 1576 MB)
Chunk at 159m finished. (RAM Avail: 1583 MB)
Chunk at 162m finished. (RAM Avail: 1567 MB)
Chunk at 165m finished. (RAM Avail: 1555 MB)
Chunk at 168m finished. (RAM Avail: 1532 MB)
Chunk at 171m finished. (RAM Avail: 1570 MB)
Chunk at 174m finished. (RAM Avail: 1510 MB)
Chunk at 177m finished. (RAM Avail: 1560 MB)
Chunk at 180m finished. (RAM Avail: 1525 MB)
Chunk at 183m finished. (RAM Avail: 1564 MB)
Chunk at 186m finished. (RAM Avail: 1562 MB)
Chunk at 189m finished. (RAM Avail: 1552 MB)
Chunk at 192m finished. (RAM Avail: 1565 MB)
Chunk at 195m finished. (RAM Avail: 1472 MB)
Chunk at 198m finished. (RAM Avail: 1494 MB)
Chunk at 201m finished. (RAM Avail: 1556 MB)
Chunk at 204m finished. (RAM Avail: 1541 MB)
Chunk at 207m finished. (RAM Avail: 1503 MB)
Chunk at 210m finished. (RAM Avail: 1483 MB)
Chunk at 213m finished. (RAM Avail: 1543 MB)
Chunk at 216m finished. (RAM Avail: 1526 MB)
Chunk at 219m finished. (RAM Avail: 1483 MB)
Chunk at 222m finished. (RAM Avail: 1506 MB)
Chunk at 225m finished. (RAM Avail: 1530 MB)
Chunk at 228m finished. (RAM Avail: 1495 MB)
Chunk at 231m finished. (RAM Avail: 1491 MB)
Chunk at 234m finished. (RAM Avail: 1505 MB)
Chunk at 237m finished. (RAM Avail: 1526 MB)
Chunk at 240m finished. (RAM Avail: 1535 MB)
Chunk at 243m finished. (RAM Avail: 1541 MB)
Chunk at 246m finished. (RAM Avail: 1521 MB)
Chunk at 249m finished. (RAM Avail: 1504 MB)
Chunk at 252m finished. (RAM Avail: 1512 MB)
Chunk at 255m finished. (RAM Avail: 1484 MB)
Chunk at 258m finished. (RAM Avail: 1496 MB)
Chunk at 261m finished. (RAM Avail: 1459 MB)
Chunk at 264m finished. (RAM Avail: 1541 MB)
Chunk at 267m finished. (RAM Avail: 1510 MB)
Chunk at 270m finished. (RAM Avail: 1503 MB)
Chunk at 273m finished. (RAM Avail: 1493 MB)
Chunk at 276m finished. (RAM Avail: 1521 MB)
Chunk at 279m finished. (RAM Avail: 1524 MB)
Chunk at 282m finished. (RAM Avail: 1511 MB)
Chunk at 285m finished. (RAM Avail: 1516 MB)
Chunk at 288m finished. (RAM Avail: 1465 MB)
Chunk at 291m finished. (RAM Avail: 1513 MB)
Chunk at 294m finished. (RAM Avail: 1515 MB)
Chunk at 297m finished. (RAM Avail: 1458 MB)
Chunk at 300m finished. (RAM Avail: 1401 MB)
Chunk at 303m finished. (RAM Avail: 1437 MB)
Chunk at 306m finished. (RAM Avail: 1451 MB)
Chunk at 309m finished. (RAM Avail: 1449 MB)
Chunk at 312m finished. (RAM Avail: 1425 MB)
Chunk at 315m finished. (RAM Avail: 1506 MB)
Chunk at 318m finished. (RAM Avail: 1509 MB)
Chunk at 321m finished. (RAM Avail: 1470 MB)
Chunk at 324m finished. (RAM Avail: 1496 MB)
Chunk at 327m finished. (RAM Avail: 1481 MB)
Chunk at 330m finished. (RAM Avail: 1496 MB)
Chunk at 333m finished. (RAM Avail: 1509 MB)
Chunk at 336m finished. (RAM Avail: 1494 MB)
Chunk at 339m finished. (RAM Avail: 1473 MB)
Chunk at 342m finished. (RAM Avail: 1474 MB)
Chunk at 345m finished. (RAM Avail: 1511 MB)
Chunk at 348m finished. (RAM Avail: 1488 MB)
Chunk at 351m finished. (RAM Avail: 1487 MB)
Chunk at 354m finished. (RAM Avail: 1454 MB)
Chunk at 357m finished. (RAM Avail: 1466 MB)
Chunk at 360m finished. (RAM Avail: 1468 MB)
Chunk at 363m finished. (RAM Avail: 1486 MB)
Chunk at 366m finished. (RAM Avail: 1422 MB)
Chunk at 369m finished. (RAM Avail: 1446 MB)
Chunk at 372m finished. (RAM Avail: 1476 MB)
Chunk at 375m finished. (RAM Avail: 1461 MB)
Chunk at 378m finished. (RAM Avail: 1471 MB)
Chunk at 381m finished. (RAM Avail: 1457 MB)
Chunk at 384m finished. (RAM Avail: 1433 MB)
Chunk at 387m finished. (RAM Avail: 1430 MB)
Chunk at 390m finished. (RAM Avail: 1420 MB)
Chunk at 393m finished. (RAM Avail: 1449 MB)
Chunk at 396m finished. (RAM Avail: 1438 MB)
Chunk at 399m finished. (RAM Avail: 1457 MB)
Chunk at 402m finished. (RAM Avail: 1449 MB)
Chunk at 405m finished. (RAM Avail: 1454 MB)
Chunk at 408m finished. (RAM Avail: 1426 MB)
Chunk at 411m finished. (RAM Avail: 1447 MB)
Chunk at 414m finished. (RAM Avail: 1442 MB)
Chunk at 417m finished. (RAM Avail: 1447 MB)
Chunk at 420m finished. (RAM Avail: 1419 MB)
Chunk at 423m finished. (RAM Avail: 1443 MB)
Chunk at 426m finished. (RAM Avail: 1437 MB)
Chunk at 429m finished. (RAM Avail: 1433 MB)
Chunk at 432m finished. (RAM Avail: 1411 MB)
Chunk at 435m finished. (RAM Avail: 1410 MB)
Chunk at 438m finished. (RAM Avail: 1372 MB)
Chunk at 441m finished. (RAM Avail: 1455 MB)
Chunk at 444m finished. (RAM Avail: 1430 MB)
Chunk at 447m finished. (RAM Avail: 1380 MB)
Chunk at 450m finished. (RAM Avail: 1422 MB)
Chunk at 453m finished. (RAM Avail: 1423 MB)
Chunk at 456m finished. (RAM Avail: 1412 MB)
Chunk at 459m finished. (RAM Avail: 1409 MB)
Chunk at 462m finished. (RAM Avail: 1389 MB)
Chunk at 465m finished. (RAM Avail: 1398 MB)
Chunk at 468m finished. (RAM Avail: 1397 MB)
Chunk at 471m finished. (RAM Avail: 1407 MB)
Chunk at 474m finished. (RAM Avail: 1375 MB)
Chunk at 477m finished. (RAM Avail: 1243 MB)
Chunk at 480m finished. (RAM Avail: 1322 MB)
Chunk at 483m finished. (RAM Avail: 1320 MB)
Chunk at 486m finished. (RAM Avail: 1291 MB)
Chunk at 489m finished. (RAM Avail: 1078 MB)
Chunk at 492m finished. (RAM Avail: 1475 MB)
Chunk at 495m finished. (RAM Avail: 1484 MB)
Chunk at 498m finished. (RAM Avail: 1431 MB)
Chunk at 501m finished. (RAM Avail: 1461 MB)
Chunk at 504m finished. (RAM Avail: 1456 MB)
Chunk at 507m finished. (RAM Avail: 1469 MB)
Chunk at 510m finished. (RAM Avail: 1467 MB)
Chunk at 513m finished. (RAM Avail: 1451 MB)
Chunk at 516m finished. (RAM Avail: 1459 MB)
Chunk at 519m finished. (RAM Avail: 1491 MB)
Chunk at 522m finished. (RAM Avail: 1451 MB)
Chunk at 525m finished. (RAM Avail: 1415 MB)
Chunk at 528m finished. (RAM Avail: 1464 MB)
Chunk at 531m finished. (RAM Avail: 1454 MB)
Chunk at 534m finished. (RAM Avail: 1458 MB)
Chunk at 537m finished. (RAM Avail: 1439 MB)
Chunk at 540m finished. (RAM Avail: 1419 MB)
Chunk at 543m finished. (RAM Avail: 1440 MB)
Chunk at 546m finished. (RAM Avail: 1448 MB)
Chunk at 549m finished. (RAM Avail: 1436 MB)
Chunk at 552m finished. (RAM Avail: 1406 MB)
Chunk at 555m finished. (RAM Avail: 1436 MB)
Chunk at 558m finished. (RAM Avail: 1445 MB)
Chunk at 561m finished. (RAM Avail: 1436 MB)
Chunk at 564m finished. (RAM Avail: 1424 MB)
Chunk at 567m finished. (RAM Avail: 1362 MB)
Chunk at 570m finished. (RAM Avail: 1425 MB)
Chunk at 573m finished. (RAM Avail: 1427 MB)
Chunk at 576m finished. (RAM Avail: 1431 MB)
Chunk at 579m finished. (RAM Avail: 1422 MB)
Chunk at 582m finished. (RAM Avail: 1425 MB)
Chunk at 585m finished. (RAM Avail: 1437 MB)
Chunk at 588m finished. (RAM Avail: 1405 MB)
Chunk at 591m finished. (RAM Avail: 1391 MB)
Chunk at 594m finished. (RAM Avail: 1369 MB)
Chunk at 597m finished. (RAM Avail: 1371 MB)
Chunk at 600m finished. (RAM Avail: 1375 MB)
Chunk at 603m finished. (RAM Avail: 1368 MB)
Chunk at 606m finished. (RAM Avail: 1407 MB)
Chunk at 609m finished. (RAM Avail: 1416 MB)
Chunk at 612m finished. (RAM Avail: 1438 MB)
Chunk at 615m finished. (RAM Avail: 1416 MB)
Chunk at 618m finished. (RAM Avail: 1366 MB)
Chunk at 621m finished. (RAM Avail: 1423 MB)
Chunk at 624m finished. (RAM Avail: 1412 MB)
Chunk at 627m finished. (RAM Avail: 1410 MB)
Chunk at 630m finished. (RAM Avail: 1407 MB)
Chunk at 633m finished. (RAM Avail: 1390 MB)
Chunk at 636m finished. (RAM Avail: 1400 MB)
Chunk at 639m finished. (RAM Avail: 1428 MB)
Chunk at 642m finished. (RAM Avail: 1377 MB)
Chunk at 645m finished. (RAM Avail: 1436 MB)
Copied AI analysis guide to: /mnt/HP_P7_Data/Audio/Standard Recordings/2026-07-14 08.49.26_Cnn14_DecisionLevelMax_mAP=0.385.pth_audioset_tagging_cnn/auditory_cognition_guide_template.md

[8/13] Result Aggregation
Aggregation complete. Internal UI resolution: 5.0000 Hz (Data Frames)
Final analysis duration: 38754.80s

[9/13] Static Eventogram (PNG)
Terminated
zezen@zezen-HP-Pavilion-x360-Convertible:~/Downloads/GitHub/audioset_tagging_cnn$ python audio_tag.py "/mnt/HP_P7_Data/Audio/Standard Recordings"
2026-12-07 18:58:42 zezen-HP-Pavilion-x360-Convertible numexpr.utils[900765] INFO NumExpr defaulting to 4 threads.
Eventogrammer, version 6.16.0
Adaptation of: https://github.com/qiuqiangkong/audioset_tagging_cnn
Recent Material Changes:
* Symlinks and aliases work: `python audio_tag.py` (a repo-root alias) no longer
  dies on imports; recursive scans follow linked folders; artifacts land next to
  the alias you typed.
* Dashboard legend is alphabetical, not AudioSet index order — 527 classes are
  now actually findable.
* audio_me.sh is gone. This script is the entry point: no `cd`, no wrapper,
  no hard-coded $HOME path. Defaults for model type, checkpoint and device.
* Folders are first-class: -d DIR [--recursive]. The model is loaded once and
  reused for every file; one file failing no longer stops the batch.
* One master grid (--ui_fps) feeds the HDF5, PNG, dashboard, CSV and JSON.
* Significance thresholds live in one THRESHOLDS dict, injected into the dashboard
  so the HTML, CSV and JSON gates cannot drift apart.
* The sanitized CBR MP3 is written to the system temp dir and deleted after the
  run; a rerun that skips inference and video skips the transcode entirely.
* Pipeline stages are named (see STAGES) and logged as [n/N] banners.

Note on the models:
* Cnn14_DecisionLevelMax (Sound Event Detection): Uses Decision-level pooling to maintain
  time resolution. Essential for generating Eventograms and high-res HDF5 logs.
* Other models: Best for global audio tagging (use the '--mode audio_tagging').

Performance & Stability:
* Processing ratio: ~15s audio per 1s CPU time for long files with no viz;
  short tracks with every artifact (PNG+HTML+CSV+JSON) land near 5s per 1s CPU,
  because the per-file CBR transcode (~5s CPU) then dominates.
* Platform Gap: works ~1.7x faster in Prooted Debian than in Termux (Eigen BLAS).
* Batch runs report wall clock, CPU and peak RSS per file at the end.

Split Suggestion:
If the file is too long, use FFmpeg to segment it first:
mkdir split_input_media && cd split_input_media && \
ffmpeg -i INPUT -c copy -f segment -segment_time 1200 output_%03d.mp4
python3 pytorch/audioset_tagging_cnn_inference_6.py -d split_input_media --dynamic_eventogram

Tips & Environment Hacks:
* For 'undefined symbol' (e.g. torch_from_blob), 'Invalid argument' crashes, or SIGABRT:
  Root Cause: ABI Collision. You likely have a mix of 'apt' (Debian) and 'pip' (Official) Torch packages.
  The C++ backend becomes a 'hollow shell'—importing the Python part works, but touching the C++ core kills the process.
  Fix: Uninstall ALL apt versions and 'pip install -U' the whole stack together to ensure binary alignment:
  Run: pip install -U torch torchaudio torchcodec --extra-index-url https://download.pytorch.org/whl/cpu
* If Torchcodec errors (e.g., 'libnvrtc.so.13 not found'):
  Root Cause: CUDA Ghosting. Standard wheels link to NVIDIA libraries.
  Fix: 'pip uninstall torchcodec' . Use the --extra-index-url above to force CPU-only binaries: 'pip install --upgrade torchcodec --extra-index-url https://download.pytorch.org/whl/cpu'. Or downgrade to match versions, use: 'pip index versions torchcodec' to match. 
* If you see 'NotImplementedError: sys.platform = android' after an update:
  Edit: /data/data/com.termux/files/usr/lib/python3.12/site-packages/torchaudio/_internally_replaced_utils.py
  Change 'if sys.platform == "linux":' to 'if sys.platform == "android":'
* If some coverage numba error: do 'apt remove python3-coverage'. Be careful with the below python modules if they have parallel apt based install versions, use one or the other then: 'python -m pip install torch torchaudio torchcodec --upgrade --extra-index-url https://download.pytorch.org/whl/cpu ' : do check these against their apt versions. For anything torch or torchcodec related: sudo apt install libpython3.* to avoid .so file linkage problems
* If: 'LibsndfileError: File contains data in an unimplemented format', then 'git clone https://github.com/libsndfile/libsndfile.git' and install it in e.g. Termux. Or run in Proot.

Dependency Versions:
Torch: 2.14.1+cpu
Torchaudio: 2.11.0+cpu
Torchcodec: 0.17.0+cpu

Swept 1 stale temp intermediate(s) from /tmp.
  /tmp/temp_cbr_877589_2026-07-14 08.49.26.mp3
Model Type: Cnn14_DecisionLevelMax
Checkpoint: /home/zezen/Downloads/GitHub/audioset_tagging_cnn/Cnn14_DecisionLevelMax_mAP=0.385.pth
Device: cpu  (no CUDA device detected)
Batch: 4 file(s); the model is loaded once and reused.

========================================================================
[1/4] /mnt/HP_P7_Data/Audio/Standard Recordings/2026-07-14 08.49.26.mp3
========================================================================

[1/13] Setup & Environment
Using device: cpu
Using CPU.

[2/13] Idempotency Check

[3/13] Model Loading — skipped; probabilities come from the existing HDF5

[4/13] Media Integrity & Recovery (Sanitary Gate)
⏭  No inference and no video requested; skipping the audio transcode.

[5/13] VFR Check & Constant Frame Rate — skipped; no audio needed

[6/13] Metadata Probe
⏲  🗃️  File duration: 10:45:11

[7/13] Chunked Model Inference — skipped; the HDF5 already holds the probabilities

[8/13] Result Aggregation
Aggregation complete. Internal UI resolution: 5.0000 Hz (Data Frames)
Final analysis duration: 38754.80s

[9/13] Static Eventogram (PNG)
Terminated
zezen@zezen-HP-Pavilion-x360-Convertible:~/Downloads/GitHub/audioset_tagging_cnn$ 
```



I can rerun it with some RAM and swap etc monitor, if needed. 
