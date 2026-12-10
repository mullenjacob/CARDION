# CARDION

**Contactless heart rate from an ordinary webcam.**

**Author:** Jacob Mullen · **Track:** Health

CARDION is an independent research project: a webcam heart-rate monitor that uses remote photoplethysmography (rPPG), the tiny colour changes in facial skin with each heartbeat, to estimate heart rate without touching the person. It finds the face, averages the skin colour over each video frame, extracts a pulse signal with standard rPPG methods (green channel, CHROM and POS), and shows a heart rate only when a quality gate judges the signal reliable. Alongside the app, the project includes a study of whether *simulated* event-camera data and spiking neural networks can match ordinary frame-based rPPG; in these experiments they could not. CARDION won the **Veritas AI High Honors Award** and a **$1,250 scholarship** in November 2026.

> **Research prototype, not a medical device.** CARDION is not clinically validated and does not provide medical advice. The accompanying paper, [`paper/main.pdf`](paper/main.pdf), is a preprint and has not been peer reviewed.

![CARDION pipeline](paper/figures/fig_architecture.png)

## How it works

1. **Face tracking:** MediaPipe face landmarks outline the face in each frame; the eyes, eyebrows and lips are masked out, leaving skin.
2. **Colour signal:** the average red, green and blue values of that skin region form a time series.
3. **Pulse extraction:** three classical rPPG methods (green, CHROM, POS) turn the colour series into a pulse waveform, which is band-pass filtered.
4. **Heart rate:** a spectral peak search over 10-second windows gives beats per minute.
5. **Quality gate:** a number is shown only when the face is tracked and still, the light is adequate, there is enough data and the methods agree. Otherwise the app says why no reading is available.

The number on screen comes from the agreeing RGB methods. The event-based estimators, the spiking neural network (SNN) and the matched ReLU network (ANN) run alongside for comparison only and never set the displayed value. All event data is simulated from normal video; no event-camera hardware is used.

## Run it

**Windows, no setup:**

1. Clone or download this repository to a short path, for example `C:\CARDION` (`Move CARDION to a short folder.bat` can do this for you).
2. Double-click **`Launch CARDION.bat`**. The first run installs a private Python environment (about 1.5 GB, internet needed once) and downloads the MediaPipe face model. Later runs work offline.
3. Your browser opens `http://127.0.0.1:8765/` (reachable only from your own computer). Choose **Live camera**, **Video file** or **Built-in demo** (a simulated face, no camera needed), then **Start**. Video is processed locally and never uploaded.
4. Optional: `Run CARDION Self-Test.bat` runs the self-test; `Test and Repair CARDION.bat` diagnoses installation problems.

**Any platform (Python 3.10 or newer, tested with 3.11):**

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     # on Linux/macOS: .venv/bin/python
.venv\Scripts\python -m pytest -q tests
.venv\Scripts\python scripts/paper_analysis.py               # recomputes the reported statistics from the saved results in out/
```

Reproducing the full study (dataset download, training, evaluation, rebuilding the paper) is described in [`REPRODUCE.md`](REPRODUCE.md). The user guide is [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md).

## Evaluation results

**Informal tests.** In all of my informal side-by-side checks, CARDION's reading was within 0 to 1 BPM of an Apple Watch or Garmin. These were anecdotal spot checks on a few people, not a controlled study, and are not evidence of accuracy; the evaluation below gives the measured error.

**Rigorous evaluation.** On the public MCD-rPPG dataset (real people recorded by a webcam, with a finger pulse sensor as reference), 60 subjects were split by person into 36 training, 12 validation and 12 test subjects. All settings were chosen on the validation subjects before the test subjects were scored. Heart rate was estimated from 10-second windows.

| test subjects (12 people) | mean absolute error | share of windows with a reading |
|---|---|---|
| RGB POS, every window | **5.78 BPM** (95 % CI 2.5 to 10.1) | 100 % |
| with the quality gate | **2.37 BPM** | **41 %** |

The quality gate makes the shown readings more accurate by withholding the hard ones: it produced a reading for only 41 % of the measurement windows (between 3 % and 72 % depending on the person), and the 2.37 BPM error applies to those windows only.

The research comparison on the same test subjects:

| method (subject-level mean absolute error) | BPM |
|---|---|
| RGB POS | 5.78 |
| ANN on simulated events | 12.82 |
| classical estimator on simulated events | 16.07 |
| SNN on simulated events | 18.89 |

Frame-based POS was more accurate than every simulated-event estimator, and the SNN showed no advantage over the matched ANN. Full tables, statistics and the test-set history are in the paper and [`docs/TEST_SPLIT_HISTORY.md`](docs/TEST_SPLIT_HISTORY.md).

## Limitations

- Not a medical device; no clinical validation.
- One dataset and 12 test subjects, so the confidence intervals are wide.
- No live-webcam accuracy study against a reference monitor has been done yet; the app's built-in Validation mode is designed for one ([`docs/VALIDATION_PROTOCOL.md`](docs/VALIDATION_PROTOCOL.md)).
- No analysis yet of skin tone, glasses, movement or low light.
- The gate trades coverage for accuracy: often it shows no reading at all.
- The test split was scored more than once (a reporting bug was found and fixed), so it is no longer strictly unseen; this is documented in the paper.
- Events are simulated from compressed video; nothing here is a claim about real event cameras. Energy figures are operation-count estimates, not measured power.

## Repository layout

| path | contents |
|---|---|
| `src/cardion_app/` | the application: streaming pipeline, quality gate, local web server and interface |
| `src/` | research code: classical rPPG, event simulation, SNN and ANN models, training, evaluation, statistics |
| `scripts/` | dataset download, experiments, analysis, paper build |
| `configs/` | settings |
| `models/` | trained SNN and ANN checkpoints (the MediaPipe face model is downloaded on first run) |
| `data/` | split manifest and checksums only; no videos or recordings ([`data/README.md`](data/README.md)) |
| `out/` | saved results used by the paper |
| `paper/` | manuscript sources, figures and PDF |
| `tests/`, `docs/`, `specs/` | tests, documentation, design notes |

## Credits

- **MCD-rPPG** dataset: Egorov et al., ACM Multimedia 2025 ([Hugging Face](https://huggingface.co/datasets/kyegorov/mcd_rppg), CC BY 4.0). Videos are not redistributed here.
- **POS** (Wang et al., 2017) and **CHROM** (de Haan and Jeanne, 2013) rPPG methods; full references in the paper.
- [Google MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker#models), OpenCV, PyTorch, snnTorch, NumPy and SciPy; optional cross-check with [v2e](https://github.com/SensorsINI/v2e); anchor check against [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox). Licence details for all third-party material: [`LICENSING.md`](LICENSING.md).

## AI assistance

Much of the software, experiment execution, analysis, literature search and first drafting was done with an AI coding assistant ([Claude Code by Anthropic](https://www.anthropic.com/claude-code)) under the author's direction; the paper's Declarations section describes this. The author is responsible for the content.

## License and citation

Code and application: MIT. Research materials (paper, documentation, figures, results, manifests, trained models): CC BY 4.0; please credit Jacob Mullen. Third-party materials keep their own licences. See [`LICENSING.md`](LICENSING.md), and cite with GitHub's **Cite this repository** button ([`CITATION.cff`](CITATION.cff)).
