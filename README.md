# SpineFlow

**Vision-based radiographic analysis and automated rehabilitative posture tracking for spinal health.**

Final Year Project, UBIT - University of Karachi.

> **Disclaimer:** SpineFlow is an academic prototype. Its output is a preliminary AI
> classification, not a medical diagnosis, and it has not been clinically validated.
> It must never replace interpretation by a qualified professional.

## What it does

1. **Spine check (gatekeeper).** A binary CNN decides whether an uploaded image looks like a spine X-ray. Anything else is rejected before diagnosis.
2. **Diagnosis.** A fine-tuned ResNet34 classifies the spine X-ray as **Normal**, **Scoliosis** or **Spondylolisthesis**, with a confidence score.
3. **Exercise plan.** A rule-based mapping suggests exercises for the predicted condition.
4. **Posture analysis.** The user uploads a video of the exercise. MediaPipe Pose extracts body landmarks frame by frame, joint angles are computed and compared with a target range, and an annotated video plus a good-form percentage is produced. No wearables or sensors are needed.
5. **Session report.** A downloadable JSON summary of the session.

## How it works

```mermaid
flowchart TD
    A["Upload X-ray"] --> B{"Gatekeeper<br/>ResNet18: Spine vs Other"}
    B -- "spine confidence below 60%" --> C["Rejected: not a spine X-ray"]
    B -- "spine confidence 60% or more" --> D["Diagnosis model<br/>ResNet34: Normal / Scoliosis / Spondylolisthesis"]
    D --> E["Exercise plan<br/>rule-based mapping"]
    E --> F["Upload exercise video"]
    F --> G["MediaPipe Pose + joint angle check"]
    G --> H["Annotated video + session report"]
```

Both CNNs use **transfer learning** (ImageNet-pretrained ResNet) in two phases: first only the new
classification head is trained, then `layer3`/`layer4` are unfrozen and fine-tuned at a low learning
rate. Training uses data augmentation on the training split only and a class-weighted loss.
This is image **classification**, not segmentation: the model gives one label per image and does not
outline individual vertebrae.

## Results

All numbers come from very small datasets, so treat them as indicative, not as proof of
real-world accuracy.

| Component | Evaluation | Result |
|---|---|---|
| Diagnosis model (v5) | Internal validation, 66 real held-out X-rays | 97.0% accuracy (macro F1 0.96) |
| Diagnosis model | External test: X-rays from Radiopaedia never used in training | v3: 2/4, v4: 3/4, v5: 5/5 (test set only 4-5 images) |
| Gatekeeper (v4) | Validation, 77 images (72 Spine / 5 Other) | 100% |
| Gatekeeper | Manual checks in the app on real chest, hand, knee, pelvis and skull X-rays | all below 6% spine confidence (rejected) |
| Posture module | Self-recorded squat video | angles tracked correctly across the full motion |

The internal validation set was split from the real images **before** augmentation to avoid
data leakage (an earlier run that split after augmentation reported an inflated 95.5%).

## Known limitations

- **Small data.** The base dataset has 338 X-rays (71 Normal / 188 Scoliosis / 79 Spondylolisthesis) plus a few dozen external images. The Spondylolisthesis class has no external test images.
- **View-angle shortcut.** Early versions tended to predict Spondylolisthesis for normal lateral X-rays, because the Spondylolisthesis training images were mostly lateral. Adding targeted lateral Normal images and class-weighted loss reduced this, but it is not guaranteed to be eliminated.
- **Gatekeeper scope.** It was trained to separate spine X-rays from X-rays of other body parts. It was not trained on non-medical images: a colour photo of a cat was accepted as "spine" (98%), and a wide panoramic dental X-ray was accepted at 73%. A chest-dominant X-ray of severe scoliosis was rejected (45% spine confidence). Only 25 "Other" images were used, and the small external spine set was later added to training, so those checks are sanity checks, not independent tests.
- **Posture module.** Only the squat target (90 degrees +/- 25) was tested on a real clip. The `hip_flexion` and `cervical_tilt` targets are provisional, and each exercise uses a single left-side joint triplet.
- Not clinically validated; not a medical device.

## Getting started

Requires **Python 3.11** (MediaPipe 0.10.14 is pinned; `mp.solutions` did not work on Python 3.13 in our tests).

```bash
git clone https://github.com/<your-username>/SpineFlow.git
cd SpineFlow

# Windows (PowerShell)
py -3.11 -m venv venv
venv\Scripts\activate

# macOS / Linux
# python3.11 -m venv venv && source venv/bin/activate

pip install -r requirements.txt
```

### Model weights

The trained weights are not stored in the repository (file size). Download them from the
**Releases** page and place both files next to `Home.py`:

- `spine_model_v5.pth` (diagnosis model)
- `gatekeeper_model_v4.pth` (spine / not-spine gatekeeper)

### Run

```bash
streamlit run Home.py
```

## Project structure

```
SpineFlow/
├── Home.py                   # Page 1: upload X-ray, gatekeeper check, diagnosis
├── pages/
│   ├── 1_Diagnosis_Result.py
│   ├── 2_Exercise_Plan.py
│   ├── 3_Upload_Video.py
│   ├── 4_Posture_Feedback.py
│   └── 5_Session_Report.py
├── utils.py                  # model loading, preprocessing, predict / gatekeeper, exercise DB, CSS
├── pose_angle_tracker.py     # MediaPipe angle extraction + form feedback
├── train_spine_cnn.py        # diagnosis model definition + data helpers + phase-1 CLI
├── train_gatekeeper.py       # gatekeeper definition + data helpers + phase-1 CLI
├── train_two_phase.py        # two-phase training with class-weighted loss (final procedure)
├── augment_dataset.py        # offline augmentation (training split only)
├── .streamlit/config.toml    # dark-blue theme
├── docs/CODE_WALKTHROUGH.md  # file-by-file explanation
└── requirements.txt
```

## Reproducing the training

Images are not included in this repository. Datasets are listed below.

```bash
# 1. Split REAL images into train/val first (class-per-folder layout)
python -c "from train_spine_cnn import split_dataset; split_dataset('raw_data', 'raw_split', 0.2)"

# 2. Add any extra real images to raw_split/train/<Class>/, then augment ONLY the training split
python augment_dataset.py --source raw_split/train --dest data/train --target_per_class 800
#    copy raw_split/val -> data/val unchanged

# 3. Diagnosis model (use your real, pre-augmentation counts for --real_counts)
python train_two_phase.py --model diagnosis --data_dir ./data \
    --real_counts Normal:63,Scol:154,Spond:64 --output spine_model_v5.pth

# 4. Gatekeeper: put all spine X-rays in gatekeeper_raw/Spine and other-body-part X-rays in
#    gatekeeper_raw/Other, then split and train
python train_gatekeeper.py --split_source gatekeeper_raw --data_dir gatekeeper_split --epochs 1
python train_two_phase.py --model gatekeeper --data_dir ./gatekeeper_split \
    --real_counts Other:25,Spine:363 --phase1_epochs 10 --phase2_epochs 10 \
    --output gatekeeper_model_v4.pth
```

(The `--epochs 1` in the gatekeeper step is only there to create the train/val split; the real
training is done by `train_two_phase.py`.) A GPU is strongly recommended.

## Datasets and credits

- Base spine X-rays: Kaggle, "The vertebrae X-ray images" (yasserhessein), derived from the Mendeley Data set "A dataset of scoliosis, spondylolisthesis, and normal vertebrae X-ray images". Please check the dataset pages for license and terms.
- Additional external X-rays (extra Normal / Scoliosis cases, and the "Other" body-part X-rays) were taken from Radiopaedia.org case images. They belong to their respective contributors, are not redistributed here, and were used for academic purposes only.
- Libraries: PyTorch / torchvision, MediaPipe, OpenCV, Streamlit, scikit-learn, Pillow.

## Team

- Muhammad Rubas
- Usama
- Syed Muhammad Zohair Zaidi

Supervisors: Dr. Nadeem Mehmood, Mr. Mukesh Kumar Rathi
Department of Computer Science / UBIT, University of Karachi

## License

No license has been chosen yet. Add a `LICENSE` file if you want others to be able to reuse the code.
