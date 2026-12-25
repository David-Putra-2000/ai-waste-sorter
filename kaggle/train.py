"""Train the 4-class waste sorter (Plastic / Paper / Food / Nothing) and export it for the browser.

Runs on Kaggle (GPU, internet on). Outputs in /kaggle/working:
  model/      tfjs graph model + metadata.json   (copy into web/model/)
  report.txt  class order, accuracies, confusion matrix
  samples/    held-out test images + keras_preds.json (used for a browser-vs-Keras parity check)
"""
import glob, json, os, random, shutil, subprocess, sys

SEED = 42
N_PER_CLASS = 400          # images per class, balanced
REAL_FRAC = 0.75           # share taken from real_world/ (rest from default/)
SIZE = 224
OUT = "/kaggle/working"
LABELS = ["Plastic", "Paper", "Food", "Nothing"]

WASTE = {
    "Plastic": ["plastic_water_bottles", "plastic_soda_bottles", "plastic_detergent_bottles",
                "plastic_food_containers", "plastic_shopping_bags", "plastic_trash_bags",
                "disposable_plastic_cutlery", "plastic_straws", "plastic_cup_lids"],
    "Paper": ["newspaper", "office_paper", "magazines", "cardboard_boxes", "cardboard_packaging"],
    "Food": ["food_waste", "eggshells", "coffee_grounds", "tea_bags"],
}
# Plain-surface texture categories from DTD, used as the stand-in "Nothing" class.
TEXTURES = ["woven", "marbled", "stratified", "matted", "grooved", "lined", "veined",
            "fibrous", "smeared", "banded", "blotchy", "knitted", "grid", "striped"]

random.seed(SEED)

# ---------------------------------------------------------------- find the data
def find_dir(name):
    hits = [p for p in glob.glob("/kaggle/input/**/" + name, recursive=True) if os.path.isdir(p)]
    assert hits, f"folder {name} not found under /kaggle/input"
    return sorted(hits, key=len)[0]

waste_root = os.path.dirname(find_dir("plastic_water_bottles"))
dtd_root = os.path.dirname(find_dir("woven"))
print("waste root:", waste_root)
print("dtd root:", dtd_root)
print("waste folders:", sorted(os.listdir(waste_root)))
print("dtd folders:", sorted(os.listdir(dtd_root)))

def imgs(folder):
    return sorted(p for p in glob.glob(folder + "/**/*", recursive=True)
                  if p.lower().endswith((".png", ".jpg", ".jpeg")))

# ---------------------------------------------------------------- build the file list
def pick_waste(folders):
    per = N_PER_CLASS // len(folders) + 1
    out = []
    for f in folders:
        real = imgs(f"{waste_root}/{f}/real_world")
        dflt = imgs(f"{waste_root}/{f}/default")
        assert real and dflt, f"missing images in {f}"
        random.shuffle(real); random.shuffle(dflt)
        k = round(per * REAL_FRAC)
        out += real[:k] + dflt[:per - k]
    random.shuffle(out)
    return out[:N_PER_CLASS]

def pick_textures():
    per = N_PER_CLASS // len(TEXTURES) + 1
    out = []
    for t in TEXTURES:
        files = imgs(f"{dtd_root}/{t}")
        assert files, f"missing textures {t}"
        random.shuffle(files)
        out += files[:per]
    random.shuffle(out)
    return out[:N_PER_CLASS]

classes = {c: pick_waste(WASTE[c]) for c in ["Plastic", "Paper", "Food"]}
classes["Nothing"] = pick_textures()

split = {"train": [], "val": [], "test": []}
for ci, name in enumerate(LABELS):
    files = classes[name]
    n_test, n_val = int(len(files) * 0.15), int(len(files) * 0.15)
    print(f"{name}: {len(files)} images")
    split["test"] += [(p, ci) for p in files[:n_test]]
    split["val"] += [(p, ci) for p in files[n_test:n_test + n_val]]
    split["train"] += [(p, ci) for p in files[n_test + n_val:]]
for k, v in split.items():
    random.shuffle(v)
    print(k, len(v))
assert not ({p for p, _ in split["train"]} & {p for p, _ in split["test"]}), "train/test overlap"

# ---------------------------------------------------------------- tf pipeline
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.keras.utils.set_random_seed(SEED)
print("TF", tf.__version__, "Keras", keras.__version__, "GPUs:", tf.config.list_physical_devices("GPU"))

def load(path):
    """Decode, centre-crop to a square, resize to 224. Float 0..255. Same recipe as the web page."""
    im = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    h, w = tf.shape(im)[0], tf.shape(im)[1]
    s = tf.minimum(h, w)
    im = tf.image.crop_to_bounding_box(im, (h - s) // 2, (w - s) // 2, s, s)
    return tf.image.resize(tf.cast(im, tf.float32), (SIZE, SIZE), method="bilinear")

def make_ds(items, train):
    paths = [p for p, _ in items]; ys = [y for _, y in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, ys))
    ds = ds.map(lambda p, y: (load(p), y), num_parallel_calls=tf.data.AUTOTUNE).cache()
    if train:
        ds = ds.shuffle(len(items), seed=SEED)
    return ds.batch(32).prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = (make_ds(split[k], k == "train") for k in ("train", "val", "test"))

augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.15),
    layers.RandomBrightness(0.2, value_range=(0, 255)),
    layers.RandomContrast(0.2),
])
train_aug = train_ds.map(lambda x, y: (tf.clip_by_value(augment(x, training=True), 0, 255), y),
                         num_parallel_calls=tf.data.AUTOTUNE)

# ---------------------------------------------------------------- model (scaling to [-1,1] is inside)
base = keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet")
base.trainable = False
inp = keras.Input((SIZE, SIZE, 3))
x = layers.Rescaling(1 / 127.5, offset=-1)(inp)          # raw 0..255 in, [-1,1] to MobileNet
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(len(LABELS), activation="softmax")(x)
model = keras.Model(inp, out)

def compile_(lr):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

compile_(1e-3)
model.fit(train_aug, validation_data=val_ds, epochs=8, verbose=2)
base.trainable = True
for l in base.layers[:-30]:
    l.trainable = False
compile_(1e-5)
model.fit(train_aug, validation_data=val_ds, epochs=6, verbose=2)

# ---------------------------------------------------------------- evaluate on the held-out test split
probs = model.predict(test_ds, verbose=0)
y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = probs.argmax(1)
cm = np.zeros((4, 4), int)
for t, p in zip(y_true, y_pred):
    cm[t, p] += 1
lines = ["Class order (model output index): " + ", ".join(f"{i}={n}" for i, n in enumerate(LABELS)),
         f"Images per class (train/val/test): {len(split['train'])//4}/{len(split['val'])//4}/{len(split['test'])//4}",
         ""]
for i, n in enumerate(LABELS):
    lines.append(f"Test accuracy {n}: {cm[i, i] / cm[i].sum():.3f}  ({cm[i, i]}/{cm[i].sum()})")
lines.append(f"Overall test accuracy: {(y_true == y_pred).mean():.3f}  ({(y_true == y_pred).sum()}/{len(y_true)})")
lines += ["", "Confusion matrix (rows = true, columns = predicted, order " + ",".join(LABELS) + "):"]
lines += ["  ".join(f"{v:4d}" for v in row) + f"   <- {LABELS[i]}" for i, row in enumerate(cm)]
report = "\n".join(lines)
print(report)
open(f"{OUT}/report.txt", "w").write(report + "\n")

# ---------------------------------------------------------------- samples for the parity check
os.makedirs(f"{OUT}/samples", exist_ok=True)
sample_info, taken = [], {i: 0 for i in range(4)}
# test_ds is not shuffled, so its order matches split["test"] and probs lines up.
for (p, y), pr in zip(split["test"], probs):
    if taken[y] >= 20:
        continue
    fn = f"{LABELS[y]}_{taken[y]:02d}" + os.path.splitext(p)[1].lower()
    shutil.copy(p, f"{OUT}/samples/{fn}")
    sample_info.append({"file": fn, "true": LABELS[y], "keras_probs": [float(v) for v in pr]})
    taken[y] += 1
json.dump(sample_info, open(f"{OUT}/samples/keras_preds.json", "w"), indent=1)

# ---------------------------------------------------------------- export SavedModel -> tfjs graph model
sm = "/tmp/saved_model"
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):   # export prints a very long tensor list
    model.export(sm)
# Sanity: the reloaded SavedModel must agree with Keras before we convert it.
loaded = tf.saved_model.load(sm)
batch = next(iter(test_ds))[0][:8]
a = model(batch, training=False).numpy()
b = list(loaded.signatures["serving_default"](tf.constant(batch)).values())[0].numpy()
assert np.allclose(a, b, atol=1e-4), "SavedModel differs from Keras model"
print("SavedModel matches Keras.")

# tensorflowjs drags in a pile of pins that fight with Kaggle's preinstalled packages.
# Install it in its own venv so nothing in the notebook environment can break.
# (Kaggle's python has no ensurepip, so `python -m venv` fails; uv makes the venv instead.)
venv = "/tmp/tfjs_venv"   # outside /kaggle/working so it is not saved as output
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
# tensorflowjs still uses np.object (gone in numpy 2, which python 3.13 needs), so use python 3.11 + numpy 1.x.
subprocess.check_call([sys.executable, "-m", "uv", "venv", "--python", "3.11", venv])
subprocess.check_call([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", f"{venv}/bin/python",
                       "tensorflowjs", "tensorflow", "numpy<2", "setuptools<81"])
# The converter imports tensorflow_decision_forests, which crashes on a protobuf clash and is only
# needed for decision-forest models. Give it an empty stand-in module (tested on a Mac the same way).
os.makedirs("/tmp/stub/tensorflow_decision_forests", exist_ok=True)
open("/tmp/stub/tensorflow_decision_forests/__init__.py", "w").close()
os.makedirs(f"{OUT}/model", exist_ok=True)
subprocess.check_call([f"{venv}/bin/tensorflowjs_converter", "--input_format=tf_saved_model",
                       "--output_format=tfjs_graph_model", "--signature_name=serving_default",
                       "--saved_model_tags=serve", sm, f"{OUT}/model"],
                      env={**os.environ, "PYTHONPATH": "/tmp/stub"})
json.dump({"labels": LABELS, "imageSize": SIZE, "input": "rgb_0_255"}, open(f"{OUT}/model/metadata.json", "w"))
size_mb = sum(os.path.getsize(f) for f in glob.glob(f"{OUT}/model/*")) / 1e6
print("model files:", sorted(os.listdir(f"{OUT}/model")), f"{size_mb:.1f} MB")
open(f"{OUT}/report.txt", "a").write(f"\nWeb model size: {size_mb:.1f} MB\n")
shutil.rmtree(sm); shutil.rmtree(venv)
