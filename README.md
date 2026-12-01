<p align="center">
  <img src="docs/art/hero.svg" width="100%" alt="Verifauna. A camera-trap species classifier that knows when it does not know.">
</p>

<p align="center">
  <a href="#watch-it-work">watch</a>&emsp;·&emsp;
  <a href="#the-trail">pipeline</a>&emsp;·&emsp;
  <a href="#doubt-on-purpose">doubt</a>&emsp;·&emsp;
  <a href="#evidence">evidence</a>&emsp;·&emsp;
  <a href="#run-it">run it</a>&emsp;·&emsp;
  <a href="#honest-limits">limits</a>
</p>

<br>

A camera trap fires in the dark and records a few blurry frames. A normal classifier will always name *some* animal, even when the picture shows nothing it has ever learned.

**Verifauna** reads the whole clip, names the animal out of **53 classes**, and then a **fuzzy-logic layer** decides whether that name deserves to be believed. When it does not, the answer is **NOT SURE**.

<br>

## Watch it work

<p align="center">
  <img src="docs/media/demo-walkthrough.webp" width="100%" alt="The demo stepping through a 16-frame ocelot clip: detection box, frame-by-frame belief and the final verdict">
</p>
<p align="center"><sub>A real test clip, frame by frame: detector box, LSTM belief so far, each frame's own guess, and the fuzzy verdict.</sub></p>

<br>

## The trail

<p align="center">
  <img src="docs/art/pipeline.svg" width="100%" alt="Sample, detect, see, remember, doubt, then one of five answers">
</p>

| Stage | What happens | Code |
|---|---|---|
| **sample** | A video, a burst of photos or one photo becomes at most 16 evenly spaced frames. | [`demo.py`](demo.py) |
| **detect** | MegaDetector v5a finds *where* the animal is, so the frame can be zoomed. Motion boxes are the fallback. | [`pipeline.py`](pipeline.py) |
| **see** | ConvNeXt-Base (ImageNet-22k, last stage fine-tuned here) turns each frame into 2048 numbers: whole view plus zoomed view. | [`common.py`](common.py) |
| **remember** | A 256-unit LSTM reads the frames in order and gives a probability for each of the 53 classes. | [`common.py`](common.py) |
| **doubt** | Mamdani fuzzy inference turns four signals into a trust score and one of five verdicts. | [`fuzzy_decide.py`](fuzzy_decide.py) |

<br>

## Doubt, on purpose

<p align="center">
  <img src="docs/art/fuzzy.svg" width="100%" alt="Fuzzy membership functions and two worked examples: an ocelot trusted at 83 and a night-time zebra held back at 24">
</p>

A softmax score alone is a poor judge of itself. So the final decision looks at four signals together, each between 0 and 1:

| Signal | The question it asks |
|---|---|
| `animal` | Did the detector really see an animal? |
| `conf` | How sure is the LSTM about its first choice? |
| `margin` | How far behind is the second choice? |
| `agree` | How many frames, judged alone, say the same thing? |

Ten readable IF-THEN rules combine them (`min` for AND, `max` to merge, centroid to defuzzify). A support below **50** for *known* means the system holds its answer back. The verdicts are `KNOWN`, `NOT SURE`, `NO ANIMAL`, `PERSON` and `VEHICLE`; the last two come from MegaDetector's own classes.

The second example above is the interesting one. A zebra, at night, barely visible. The network's top guess is *spotted hyena*, ahead of *plains zebra* by less than one point. Every frame "agrees", because there is only one. The rules still refuse to name it.

<br>

## Evidence

<p align="center">
  <img src="docs/art/clips.svg" width="100%" alt="444 test clips as dots: 324 named correctly, 24 named wrongly, 96 held back">
</p>

The doubt layer has a price, and the chart shows it: of the 96 clips it held back, 52 would have been right. In return, 44 wrong names never reached the user.

| Test set | Clips | Accuracy | Precision | Recall | F1 | Says KNOWN | Right when KNOWN |
|---|--:|--:|--:|--:|--:|--:|--:|
| **All three areas** | 444 | **84.7%** | 85.5% | 82.9% | 0.834 | 78% | **93.1%** |
| Missouri | 291 | 85.6% | 82.0% | 81.1% | 0.813 | 84% | 90.6% |
| ENA24 | 95 | 89.5% | 87.2% | 85.0% | 0.853 | 77% | 100% |
| Snapshot Kruger | 58 | 72.4% | 77.2% | 72.2% | 0.731 | 53% | 96.8% |

<sub>Precision, recall and F1 are macro averages. Reproduce with `python -m training.13_evaluate_own`; per-clip answers are in [`outputs/test_predictions.csv`](outputs/test_predictions.csv).</sub>

For comparison, the earlier 20-species version scored 84.5% on the same Missouri clips. The final model scores 85.6% there while knowing many more animals.

<p align="center">
  <img src="docs/art/confusion.svg" width="100%" alt="Confusion matrix over 53 classes; the most frequent mix-ups are between similar deer">
</p>

<p align="center">
  <img src="docs/art/training.svg" width="100%" alt="LSTM training curve; best validation accuracy 90.3 percent">
</p>

<br>

## What it can name

<p align="center">
  <img src="docs/art/species.svg" width="100%" alt="53 classes drawn as a ring, coloured by camera-trap area, with 3,001 sequences in total">
</p>

Sequences are split as a whole into train, validation and test, so no frame of one clip ever appears in two sets.

<br>

## The field station

A local web app (FastAPI and a single HTML file) to replay example clips or drop in your own.

<table>
  <tr>
    <td width="50%"><img src="docs/media/demo-red-deer.jpg" alt="Red deer identified in a daytime clip"></td>
    <td width="50%"><img src="docs/media/demo-kruger.jpg" alt="Plains zebra identified at Kruger National Park"></td>
  </tr>
  <tr>
    <td align="center"><sub>daylight burst · named</sub></td>
    <td align="center"><sub>Kruger, single photo · named</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/demo-not-sure.jpg" alt="A faint night-time zebra answered with Not sure"></td>
    <td><img src="docs/media/demo-report.jpg" alt="Session report with trust per answer and a test log"></td>
  </tr>
  <tr>
    <td align="center"><sub>too faint to call · <b>not sure</b></sub></td>
    <td align="center"><sub>session report</sub></td>
  </tr>
</table>

<br>

## Run it

```bash
git clone https://github.com/Tanmaysingh04/verifauna.git
cd verifauna
pip install -r requirements.txt

# 1. the fine-tuned CNN (350 MB, too large for git)
curl -L -o models/cnn.pt https://github.com/Tanmaysingh04/verifauna/releases/download/v1.0.0/cnn.pt

# 2. MegaDetector v5a, which ships inside the SpeciesNet model bundle
python -c "import kagglehub; kagglehub.model_download('google/speciesnet/pyTorch/v4.0.3a/1')"
```

Try the bundled 16-frame clip:

```bash
python demo.py examples/ocelot
```

```text
KNOWN: Ocelot (Leopardus pardalis)  trust 83/100
```

Or open the web app at <http://127.0.0.1:7860> and upload a video, a burst or a photo:

```bash
python demo.py
```

The trained LSTM is already in [`models/`](models/). Developed on Python 3.14 and PyTorch 2.10 on Apple Silicon; CUDA and CPU are selected automatically when available. Without MegaDetector weights, uploads fall back to motion boxes, which is much weaker.

> A fresh clone starts in upload mode. The built-in example browser appears once the dataset frames have been downloaded into `data/`.

<br>

## Retrain it

Run every step from the repository root.

| Step | Command | Does |
|--:|---|---|
| 1 | `python -m training.01_download` | fetches up to 16 frames per Missouri sequence |
| 2 | `python -m training.02_split` | splits by whole sequence, stratified by species |
| 3 | `python -m training.03_animal_crops` | makes the zoomed animal view for every frame |
| 4 | `python -m training.04_train_cnn` | fine-tunes ConvNeXt-Base |
| 5 | `python -m training.10_more_species` | fetches ENA24 and Snapshot Kruger <sup>†</sup> |
| 6 | `python -m training.11_prepare_more` | prepares them |
| 7 | `python -m training.05_extract_features --v4` | extracts per-frame features |
| 8 | `python -m training.06_train_lstm --features convnext --v4` | trains the LSTM |
| 9 | `python -m training.13_evaluate_own` | scores the held-out test clips |
| 10 | `python -m tools.make_art` | redraws every graphic on this page from the results |

<sub>† Step 5 reuses the real-world hold-out list and metadata prepared by `experiments/08_wildset.py`, so run that first.</sub>

<br>

## Map

```text
verifauna
├── demo.py            web app and command line
├── pipeline.py        one clip: detection, features, LSTM, verdict
├── fuzzy_decide.py    the rules and Mamdani inference, about 50 lines
├── common.py          FrameCNN, SeqLSTM, motion boxes, settings
├── foundation.py      MegaDetector wrapper (plus helpers for the experiments)
├── ui.html            the whole interface
├── training/          numbered data, training and evaluation scripts
├── experiments/       zero-shot baselines and earlier versions, kept as history
├── tools/             artwork builder and live training monitor
├── examples/          one runnable ocelot clip
├── models/            trained LSTM (the CNN is in Releases)
├── data/              split lists and detector boxes (images are not stored here)
└── outputs/           metrics, per-clip predictions, figures
```

**Experiments.** Two large pretrained models were also tried zero-shot on the Missouri test clips: SpeciesNet reached 75.9% and BioCLIP 2 reached 80.1% (with a location filter available). They are not part of the final system.

<br>

## Honest limits

- **Not a general animal recogniser.** It knows 53 labels. One of them is a catch-all, *bird (unspecified)*.
- **The doubt layer is not a guarantee.** It still named 24 test clips wrongly, and an unfamiliar animal can slip through with a confident wrong name.
- **ENA24 and Kruger are single photos,** so the LSTM sees only one frame there.
- **Same camera sites in train and test** for ENA24 and Kruger. Treat those numbers as in-domain; new sites will score lower.
- **Kruger is the weakest area,** with few photos per species and many night infrared shots.
- **Small test sets per class.** *Horse* has no test clip at all.
- **No Indian data yet.** Clips from Corbett or Rajaji National Park would be the natural next step.

<br>

## Credits

- **Images and labels:** [Missouri Camera Traps](https://lila.science/datasets/missouricameratraps) (Zhang et al., 2016), [ENA24-detection](https://lila.science/datasets/ena24detection) (Yousif et al., 2019) and [Snapshot Kruger](https://lila.science/datasets/snapshot-kruger) (Snapshot Safari), all through [LILA BC](https://lila.science) under the Community Data License Agreement (permissive). The hero art is drawn from a Missouri Camera Traps frame.
- **Detector:** [MegaDetector](https://github.com/agentmorris/MegaDetector) (Beery, Morris and Yang, 2019).
- **Backbone:** [ConvNeXt](https://arxiv.org/abs/2201.03545) (Liu et al., 2022) through [timm](https://github.com/huggingface/pytorch-image-models).
- **Libraries:** PyTorch, scikit-fuzzy, OpenCV, FastAPI. Map tiles in the demo are from Esri World Imagery.

**Verifauna** = *verify* + *fauna*: check the answer before naming the animal.

<sub>Built as a university project for Fuzzy Logic and Neural Networks. Code and trained weights are under the [MIT License](LICENSE); third-party data and models keep their own licenses.</sub>
