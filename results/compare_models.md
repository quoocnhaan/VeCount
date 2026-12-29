# best.pt against freeze_10.pt: freeze_10.pt wins

> **The names have changed since this comparison.** The winner, `freeze_10.pt`, is now published as `best.pt` on
> [Hugging Face](https://huggingface.co/quoocnhaan/VeCount). The `best.pt` in this report is an older checkpoint that
> is not published. The notes under "What changed" describe the code as it was then.

On the dev videos freeze_10.pt made 50 counting mistakes (missed plus extra crossings) and best.pt made 58. That is 8 fewer; the rule needed at least 5. The website now uses freeze_10.pt.

Settings picked on dev:
- best.pt: conf 0.15, buffer 30, match 0.8
- freeze_10.pt: conf 0.45, buffer 60, match 0.8

| | dev best.pt | dev freeze_10.pt | final best.pt | final freeze_10.pt |
|---|---|---|---|---|
| True crossings | 851 | 851 | 961 | 961 |
| Counted | 839 | 835 | 946 | 957 |
| Counting accuracy | 96.2% | 97.4% | 96.1% | 96.5% |
| Correct | 816 | 818 | 921 | 935 |
| Missed | 35 | 33 | 40 | 26 |
| Extra | 23 | 17 | 25 | 22 |
| **Missed plus extra** | **58** | **50** | **65** | **48** |
| Correct crossing, wrong class | 4 | 4 | 9 | 8 |
| Buses counted twice | 5 | 0 | 3 | 3 |
| Cars: counted / true (accuracy) | 749 / 768 (96.2%) | 756 / 768 (97.4%) | 848 / 863 (95.0%) | 862 / 863 (96.2%) |
| Buses: counted / true (accuracy) | 83 / 78 (85.9%) | 75 / 78 (88.5%) | 88 / 85 (96.5%) | 86 / 85 (94.1%) |
| Others: counted / true (accuracy) | 7 / 5 (20.0%) | 4 / 5 (80.0%) | 10 / 13 (46.2%) | 9 / 13 (53.8%) |

Counting accuracy adds up the counting error of each video, so it can be below 100% even when the totals match. "Others" has too few vehicles to judge. "Buses counted twice" means an extra crossing that lies inside the labelled box of a bus that was already counted correctly, going the same way.

Speed, finding and tracking only, 500 frames of MVI_40771, three runs each: best.pt 10.5 to 10.7 ms per frame, freeze_10.pt 10.3 to 10.6. No real difference.

## How sure is this?
- The final videos, which played no part in the decision, agree: 48 mistakes against 65.
- The lead on dev is modest and depends on the settings. At best.pt's own settings (0.15, 30, 0.8) both models make 58 mistakes.
- On the final videos freeze_10.pt is slightly worse on bus accuracy (94.1% against 96.5%).
- Confidence 0.10 was not tried for either model, because 0.45, not 0.15, came out best for freeze_10.pt.

## What changed
- track.py: MODEL names the model in use and MODELS holds the settings for each. To go back, set MODEL = "best.pt" and restart the site.
- app.py: loads the model named in track.py. The confidence slider now starts at 0.45.
- evaluate.py: takes a model file, for example `evaluate.py dev freeze_10.pt`. Saved boxes are now in outputs/detections/best and outputs/detections/freeze_10; the 40 existing best.pt files were moved into the first. The folder goes by file name, so delete it if you replace a model file with a retrained one of the same name.
- New tables in outputs/: tune_dev_freeze_10.txt, result_dev_freeze_10.txt, result_final_freeze_10.txt.

## Checks
- After the change, best.pt gives exactly its old dev and final tables.
- All 7 tests in test_track.py pass. They cover the line counter, not the model choice.
- The site was idle, was restarted and is running at http://127.0.0.1:7860. It will not start again by itself after a PC reboot.
- In a browser (automated Chromium), the sample video with a drawn line finished all 500 frames, counted 34 vehicles, and the result video loaded. That 34 was not compared with the labels. This left one extra video in outputs/, sample_MVI_40771_20261220_125330.mp4.
- best.pt and freeze_10.pt have the same checksums as before. Nothing was uploaded.
- Not checked: the Stop button and other videos on the restarted site.
