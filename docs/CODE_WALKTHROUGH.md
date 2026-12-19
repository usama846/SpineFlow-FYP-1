# SpineFlow - Code Walkthrough

A plain-language, function-by-function explanation of the code in this repository.

---

## 1. `train_spine_cnn.py` — trains the X-ray classifier

**What it's for:** teaches a neural network to look at an X-ray and predict Normal / Scoliosis / Spondylolisthesis.

### `split_dataset(source_dir, dest_dir, val_ratio=0.2)`
Takes a folder of real images (one subfolder per class) and randomly splits each class 80/20 into `train/` and `val/` folders. We run this **before** augmentation specifically to prevent data leakage — if we split after augmenting, near-duplicate copies of the same original photo could end up on both sides, making the model's test score fake.

### `get_dataloaders(data_dir, batch_size, img_size)`
Prepares the images for the model:
- `transforms.Grayscale(num_output_channels=3)` — X-rays are naturally black-and-white, but the pretrained model expects 3-channel (color) input, so we duplicate the single channel into three.
- `Resize((224,224))` — ResNet was trained on 224×224 images, so all our images must match that size.
- `RandomHorizontalFlip`, `RandomRotation`, `ColorJitter` — only applied to *training* data, these slightly vary each image every time it's shown to the model during training, which helps it generalize instead of memorizing.
- `Normalize(...)` — scales pixel values using the same mean/std ImageNet was trained with, since we're reusing ImageNet's pretrained weights.
- `ImageFolder` — a built-in PyTorch tool that automatically treats each subfolder name as a class label.

### `build_model(num_classes, freeze_backbone=True)`
Loads **ResNet34**, a convolutional neural network already trained on 1 million general images (ImageNet). We don't train from scratch — that would need way more data than we have. Instead:
- `freeze_backbone=True` locks all the pretrained layers so their learned features (edges, shapes, textures) aren't destroyed
- We replace the final layer (`model.fc`) with a new one sized for our 3 classes instead of ImageNet's 1000 classes

**This is "transfer learning"** — reusing knowledge from a much bigger, unrelated dataset and adapting just the final decision-making part to our specific problem.

### `train(model, train_loader, val_loader, ...)`
The actual training loop, run once per epoch (one full pass through all training images):
1. **Forward pass:** feed a batch of images through the model, get predictions
2. **Loss calculation:** `CrossEntropyLoss` measures how wrong the predictions were
3. **Backward pass:** `loss.backward()` calculates how to adjust the model's weights to be less wrong
4. **Optimizer step:** `optimizer.step()` actually applies that adjustment
5. After each epoch, it evaluates on the validation set (images the model never trains on) to check if it's actually learning general patterns, not memorizing
6. Keeps a copy of the best-performing version (`best_weights`) in case later epochs get worse (overfitting)
7. Prints a final `classification_report` — precision/recall/F1 per class — and a confusion matrix

### `main()`
Just wires the above together: reads command-line arguments (like `--epochs 15`), builds the model, trains it, saves the final weights to a `.pth` file.

**Note:** in our actual Kaggle session, after this basic training we ran an extra **fine-tuning phase** manually (not in this file) — unfreezing `layer3`/`layer4` and training further at a lower learning rate. That's what pushed accuracy from 89% to 98%.

---

## 2. `augment_dataset.py` — expands the small dataset

**What it's for:** our real dataset only has ~330 images total, too few to train a strong CNN. This script creates realistic variations to grow it to ~3,000 images.

### `random_rotate`, `random_flip`, `random_brightness_contrast`, `random_zoom_crop`, `add_slight_noise`
Each is a small, independent transformation applied to a copy of a real image — a slight rotation, a small brightness shift, a tiny zoom, etc. None of these change what the X-ray actually shows medically; they just simulate natural variation (different machines, slightly different patient positioning).

### `augment_once(img)`
Chains all five transformations together in sequence to produce one new augmented image from one original.

### `expand_class(src_dir, dest_dir, target_count)`
For one class folder:
1. First copies every real image once, unchanged — we never throw away real data
2. Then keeps generating new augmented images (picking a random real image each time and transforming it) until we hit the target count (e.g. 1000 per class)

### `main()`
Loops this over every class folder and reports totals.

**Key point to remember:** this only ever touches the **training** portion of the data. The validation set stays 100% real, untouched images — that's what makes our final accuracy trustworthy.

---

## 3. `pose_angle_tracker.py` — analyzes exercise videos

**What it's for:** watches a video of a patient exercising and checks their joint angles against a target range.

### `EXERCISE_TARGETS` (dictionary)
Defines, per exercise, which three body landmarks form the angle we care about, what the ideal angle is, and how much deviation is acceptable. E.g. squat uses Hip–Knee–Ankle, target 90°, tolerance ±25°.

### `calculate_angle(a, b, c)`
Pure geometry/math: given three (x,y) points, calculates the angle at the middle point using the **dot product formula** (`cos(angle) = (BA·BC)/(|BA||BC|)`, then `arccos` to get degrees back). This is standard vector math, not anything MediaPipe-specific.

### `get_landmark_xy(landmarks, name, w, h)`
MediaPipe gives landmark coordinates as fractions between 0 and 1 (relative position in frame). This converts them into actual pixel coordinates using the frame's width/height, since our angle math needs real coordinates.

### `analyze_video(video_path, exercise, ...)`
The main function, run frame by frame:
1. `mp_pose.Pose(...)` — loads Google's pretrained pose detection model (MediaPipe). We didn't train this ourselves — it's a mature, existing model we're building on top of.
2. For every video frame: convert BGR→RGB (MediaPipe expects RGB), run pose detection, and if a person is found, extract the 3 relevant joint coordinates
3. Calculate the angle, compare it to the target ± tolerance
4. Draw the skeleton overlay and feedback text directly onto the frame (`mp_drawing.draw_landmarks`, `cv2.putText`)
5. Write that frame into the output annotated video
6. Track every frame's result in a list, and at the end calculate what percentage of frames were "good form"
7. Save everything to a JSON report

**Why "no person detected" happened during testing:** MediaPipe needs a reasonably full view of the body (not just a tight zoom on one body part) and decent lighting to detect the skeleton at all — this isn't a bug, it's a real limitation of pose-detection models in general.

---

## 4. `utils.py` — shared logic for the web app

### `load_model()`
Loads our trained `.pth` file once and keeps it cached in memory (`@st.cache_resource`) so it doesn't reload from disk on every single page interaction — that would be slow.

### `predict_xray(image)`
Takes an uploaded image, applies the *exact same* preprocessing used during training (grayscale→3-channel, resize, normalize — this consistency matters, mismatched preprocessing silently breaks accuracy), runs it through the model, and converts the raw output into a readable class name + confidence percentage using `softmax` (which turns raw scores into probabilities that sum to 100%).

### `EXERCISE_DB`
A plain Python dictionary mapping each diagnosis class to a list of matched exercises — this is the "rule-based mapping engine" from the proposal (SO2). It's intentionally simple (no machine learning needed here) because exercise-to-diagnosis mapping is well-established medical knowledge, not something that needs to be learned from data.

### `inject_css()`
Injects custom CSS into the Streamlit page to apply the navy/dark-blue theme — targets specific UI elements like the upload box, buttons, and metric cards by their internal Streamlit component names.

---

## 5. The six page files (`Home.py` + `pages/*.py`)

All five `pages/*.py` files follow the same pattern, so understanding one explains all of them:

1. `st.set_page_config(...)` — sets the browser tab title
2. `inject_css()` — applies the theme
3. A **guard check** at the top: `if "prediction" not in st.session_state: ...` — this prevents someone from jumping straight to, say, the results page without ever uploading an X-ray. If the expected data isn't there, it shows a warning and a button back to the correct starting point.
4. Displays whatever that page needs to show (image, chart, video, table)
5. A button that either calls a function (like `predict_xray()` or `analyze_video()`) or navigates to the next page using `st.switch_page(...)`

**`st.session_state`** is the key concept tying everything together — it's a dictionary-like object that persists as the user clicks through different pages, so data collected on Page 1 (like the diagnosis) is still available all the way through to Page 6 (the final report), without needing a database.

---

## Addendum — the generalization bug we found and fixed (v3 → v5)

After the model (v3) hit 98% on its internal validation set, testing it on real X-rays sourced from *outside* the training dataset (Radiopaedia) revealed genuine Normal X-rays being misclassified as Spondylolisthesis. Here's what we did about it, step by step:

**1. Diagnosed it visually before touching any code.** We plotted sample images from each class side by side and noticed a pattern: almost all Spondylolisthesis training images were lateral (side) views, while almost all Normal images were frontal views. With so little real lateral-view data for "Normal," the model likely learned a shortcut — "lateral view → predict Spondylolisthesis" — instead of purely reading vertebral alignment. This is called **shortcut learning**, a well-documented failure mode in small medical imaging datasets.

**2. Sourced targeted real data.** Instead of just adding more random images, we specifically searched for real, confirmed-diagnosis **lateral-view Normal** X-rays from Radiopaedia — directly targeting the exact gap causing the shortcut.

**3. Added class-weighted loss.** In the training loop, we changed:
```python
criterion = nn.CrossEntropyLoss()
```
to:
```python
weights = torch.tensor([total_real / real_counts[c] for c in classes])
criterion = nn.CrossEntropyLoss(weight=weights)
```
This makes the model's loss penalize mistakes on rarer classes (like Normal, which has fewer real source images) more heavily — a standard technique for class imbalance.

**4. Built a genuinely external test set.** We held back several of the newly sourced images — never used in training or augmentation — purely to measure real-world generalization. This is different from the internal validation set, which still came from the same original dataset.

**5. Iterated and measured, honestly.** External test accuracy: **v3 → 50%, v4 → 75%, v5 → 100%** (on a small 4-5 image test set each time — a small sample, but a consistent, explainable improvement tied to a specific fix each round, not random noise).

**6. Re-verified inside the actual deployed app**, not just the training notebook — confirming the fix holds end-to-end, not just in a controlled script.

---

## Design FAQ

**"Why ResNet34 and not something simpler/bigger?"**
It's a well-established, well-documented balance point — small enough to fine-tune quickly on limited data and hardware, but deep enough to have learned rich, general image features from ImageNet that transfer well to a new domain like X-rays.

**"Why MediaPipe instead of building your own pose detector?"**
Building an accurate pose-estimation model from scratch would require its own massive labeled dataset and is a research problem in itself — completely out of scope for a 6-week FYP. Using a mature, pretrained, production-grade library and building our *own* logic on top of it (the angle calculations, exercise-specific targets, feedback system) is standard, legitimate engineering practice.

**"How do you know your accuracy is real and not overfit?"**
Because we specifically restructured the pipeline to prevent data leakage — splitting real images into train/validation *before* any augmentation, and evaluating only on real, previously-unseen images. We can explain the leakage bug we found and fixed as evidence we understand this properly, not just got a lucky number.

**"What's the biggest limitation right now?"**
Dataset size — only ~330 real X-ray images, which is small even after augmentation. It's an honest limitation shared by most publicly available medical imaging datasets, not a flaw in the method itself.

**"Did you test the model on data it wasn't trained on?"**
Yes. We found a real generalization failure (Normal X-rays misclassified as Spondylolisthesis) specifically *because* we tested externally rather than trusting the internal validation number alone. We root-caused it, fixed it with targeted data and class-weighted loss, and re-measured — external accuracy went from 50% to 100% across three iterations. See the Addendum above for the full story.


---

## Addendum — the gatekeeper (`train_gatekeeper.py`, used by `utils.py`)

The diagnosis model has only three outputs, so it will label *any* image (even a chest X-ray) as Normal, Scoliosis or Spondylolisthesis. The gatekeeper fixes this by running first.

- **Model:** ResNet18 (ImageNet weights) with a new 2-class head, `['Other', 'Spine']`. Same two-phase transfer learning as the diagnosis model (see `train_two_phase.py`).
- **Data:** all spine X-rays (Normal + Scoliosis + Spondylolisthesis merged into one "Spine" label) versus X-rays of other body parts (chest, hand, skull, knee, pelvis).
- **At prediction time:** `utils.check_is_spine_xray()` preprocesses the image exactly like training, takes the softmax probability of "Spine", and compares it with `GATEKEEPER_THRESHOLD = 0.60`. Below the threshold, `Home.py` shows an error and the diagnosis model is never called.
- **Limit:** it only learned to separate spine X-rays from other *X-rays*. Non-medical photos were not in its training data and can slip through (see the README for the tests we ran).
- `utils.load_gatekeeper()` is cached with `@st.cache_resource`, like `load_model()`, so the weights are read from disk once per server process. After replacing a `.pth` file you must restart Streamlit.
