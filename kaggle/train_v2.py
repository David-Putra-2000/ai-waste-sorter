"""Stage 2 of the v2 waste sorter (GPU): train two EfficientNetV2 sizes, export to tfjs, compare with the old model.

Needs the output of prep_v2.py and of the old train.py kernel (kernel_sources).
Outputs in /kaggle/working:
  b0/ s/        tfjs graph model (float16) + metadata.json + report.txt
  eval.json     old and new models on the three test sets
  compare.txt   the same, readable
  samples/      labelled test images (clean + webcam style) + probs.json, for the browser parity check
  counts.txt, train_preview.jpg
"""
import collections, contextlib, csv, glob, io, json, os, random, shutil, subprocess, sys, time, zipfile

SMOKE = 0                       # 1 = a few minutes, tiny data, to catch crashes in export and evaluation
SEED = 42
OUT = "/kaggle/working"
LABELS = ["Plastic", "Paper", "Food", "Nothing"]
SURE = 0.85                     # same threshold as web/index.html
# per-folder CLIP thresholds that differ from the defaults below, set after looking at prep_v2.py's sheets
THRESH = {"office_paper": 0.96, "newspaper": 0.6}
THRESH_DEFAULT, THRESH_NOTHING = 0.5, 0.6
TRAIN_CAP = 3000                # most training images per class
EPOCH_PER_CLASS = 100 if SMOKE else 2800
EPOCHS = (1, 1) if SMOKE else (3, 9)        # frozen base, then everything
MODELS = [("b0", "EfficientNetV2B0", 224), ("s", "EfficientNetV2S", 260)]
S_DEADLINE = 45 * 60            # stop fine-tuning after this many seconds of kernel time
T0 = time.time()

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
tf.keras.utils.set_random_seed(SEED)
cv2.setNumThreads(0)
print("TF", tf.__version__, "Keras", keras.__version__, "GPUs:", tf.config.list_physical_devices("GPU"))

def one(pattern):
    hits = glob.glob("/kaggle/input/**/" + pattern, recursive=True)
    assert hits, f"{pattern} not found under /kaggle/input"
    return sorted(hits, key=len)[0]

PREP = os.path.dirname(one("index.csv"))
OLD = os.path.dirname(one("samples/keras_preds.json")).rsplit("/", 1)[0]

# ---------------------------------------------------------------- choose images: CLIP filter, drop near-copies, balance
zf = zipfile.ZipFile(f"{PREP}/cache.zip")
def load(r):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(zf.read(r["id"] + ".jpg"), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def phash(rgb):
    d = cv2.dct(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8]
    return int.from_bytes(np.packbits((d > np.median(d)).ravel()).tobytes(), "big")

rows = list(csv.DictReader(open(f"{PREP}/index.csv")))
assert not any(r["split"] != "train" and r["near_old"] == "1" for r in rows), "old-model training data leaked into val/test"
rng = random.Random(SEED)
dropped = collections.Counter()
# prep_v2.py's "group" keeps copies AND photo bursts on one side of the split; only real near-copies are removed here
group_size = collections.Counter(r["group"] for r in rows)
kept, hashes = [], collections.defaultdict(list)
def near_copy(r):
    if group_size[r["group"]] == 1:
        return False
    h = phash(load(r))
    if any(bin(h ^ k).count("1") <= 8 for k in hashes[r["group"]]):
        return True
    hashes[r["group"]].append(h)
    return False
for r in rows:
    t = THRESH.get(r["folder"], THRESH_NOTHING if r["cls"] == "Nothing" else THRESH_DEFAULT)
    if float(r["score"]) < t:
        dropped[r["cls"], "CLIP: does not match folder"] += 1
    elif r["mixed"] == "1":
        dropped[r["cls"], "duplicate filed under two classes"] += 1
    elif near_copy(r):
        dropped[r["cls"], "near-duplicate"] += 1
    else:
        kept.append(r)

pool = collections.defaultdict(list)          # (split, class) -> rows
for r in kept:
    pool[r["split"], r["cls"]].append(r)

def cap_by_source(items, per_source):
    by = collections.defaultdict(list)
    for r in items:
        by[r["source"]].append(r)
    out = []
    for src in sorted(by):
        out += rng.sample(by[src], min(per_source, len(by[src])))
    return out

def balanced_train(items, cap):
    """Small sources keep everything; the big ones share what is left of the cap evenly."""
    by = collections.defaultdict(list)
    for r in items:
        by[r["source"]].append(r)
    out, left = [], cap
    order = sorted(by, key=lambda s: len(by[s]))
    for k, src in enumerate(order):
        take = rng.sample(by[src], min(len(by[src]), left // (len(order) - k)))
        out += take; left -= len(take)
    return out

# hands are only used pasted onto room backgrounds; textures stay a small share of "Nothing"
hands = {s: [r for r in pool[s, "Nothing"] if r["source"] == "11k-hands"] for s in ("train", "val", "test")}
for s in hands:
    pool[s, "Nothing"] = [r for r in pool[s, "Nothing"] if r["source"] != "11k-hands"]
dtd = [r for r in pool["train", "Nothing"] if r["source"] == "dtd"]
drop_dtd = {r["id"] for r in rng.sample(dtd, max(0, len(dtd) - 300))}
pool["train", "Nothing"] = [r for r in pool["train", "Nothing"] if r["id"] not in drop_dtd]

# magazine covers are mostly big faces: keep them few, or "Paper" learns to mean "a person" again
mags = [r for r in pool["train", "Paper"] if r["folder"] == "magazines"]
drop_mags = {r["id"] for r in rng.sample(mags, max(0, len(mags) - 150))}
pool["train", "Paper"] = [r for r in pool["train", "Paper"] if r["id"] not in drop_mags]

train, val, test = {}, {}, {}
for c in LABELS:
    train[c] = balanced_train(pool["train", c], TRAIN_CAP)
    val[c] = cap_by_source(pool["val", c], 80)
    test[c] = cap_by_source(pool["test", c], 160)
# ceiling fans and bare walls are in most webcam frames: make sure the best matches are in training
have = {r["id"] for r in train["Nothing"]}
for key in ("fan", "wall"):
    train["Nothing"] += [r for r in sorted(pool["train", "Nothing"], key=lambda r: -float(r[key]))[:150] if r["id"] not in have]
    have = {r["id"] for r in train["Nothing"]}
# every held-out person / room photo, for the third test set
nothing_test = cap_by_source([r for r in pool["test", "Nothing"] if r["source"] in ("coco", "mit-indoor", "lfw")], 500)
if SMOKE:
    for d in (train, val, test):
        for c in LABELS:
            d[c] = d[c][:60]
    nothing_test = nothing_test[:60]

lines = [f"{'class':8s} {'split':6s} {'images':>6s}  by source"]
for c in LABELS:
    for name, d in (("train", train), ("val", val), ("test", test)):
        by = collections.Counter(r["source"] for r in d[c])
        lines.append(f"{c:8s} {name:6s} {len(d[c]):6d}  " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
lines.append(f"hands (pasted only): " + ", ".join(f"{k} {len(v)}" for k, v in hands.items()))
lines.append(f"held-out people/rooms set: {len(nothing_test)}")
lines += [""] + [f"removed {c:8s} {why}: {n}" for (c, why), n in sorted(dropped.items())]
lines += [f"left after cleaning {c:8s}: " + str(sum(len(pool[s, c]) for s in ('train', 'val', 'test'))) for c in LABELS]
print("\n".join(lines))
open(f"{OUT}/counts.txt", "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- load pixels and cut out items on plain backgrounds
def cutout(im, any_colour=False):
    """Mask of the object if the photo has a plain near-white (or, for leaves/hands, any plain) background, else None."""
    ring = np.concatenate([im[:6].reshape(-1, 3), im[-6:].reshape(-1, 3), im[:, :6].reshape(-1, 3), im[:, -6:].reshape(-1, 3)]).astype(np.int16)
    med = np.median(ring, 0)
    tol = 40 if any_colour else 22
    if (np.abs(ring - med).max(1) <= tol).mean() < 0.85 or not (any_colour or (med.min() >= 200 and med.max() - med.min() <= 30)):
        return None
    close = (np.abs(im.astype(np.int16) - med).max(2) <= tol).astype(np.uint8)
    n, lab = cv2.connectedComponents(close, connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    fg = (~(np.isin(lab, edge) & (close == 1))).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if not 0.04 <= (fg > 0).mean() <= 0.75:
        return None
    return cv2.GaussianBlur(cv2.erode(fg, np.ones((3, 3), np.uint8)), (3, 3), 0)

class Item:
    def __init__(self, r, y):
        self.r, self.y, self.im = r, y, load(r)
        self.mask = cutout(self.im, r["source"] == "leaves") if y < 3 else None

def prepare(d):
    return [[Item(r, y) for r in d[c]] for y, c in enumerate(LABELS)]

train_items, val_items, test_items = prepare(train), prepare(val), prepare(test)
def load_hands(rs):
    out = [(im, m) for im, m in ((im, cutout(im, True)) for im in map(load, rs[:40 if SMOKE else 400])) if m is not None]
    print("hand cut-outs:", len(out), "of", len(rs))
    return out
hand_cut = {s: load_hands(v) for s, v in hands.items()}
for c, items in zip(LABELS, train_items):
    print(c, "train images with a usable cut-out:", sum(i.mask is not None for i in items))

# ---------------------------------------------------------------- augmentation and compositing
def warp(im, mask, size, angle, scale, centre, flip, border=cv2.BORDER_REFLECT):
    if flip:
        im = im[:, ::-1]
        mask = None if mask is None else mask[:, ::-1]
    h, w = im.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (centre[0] - w / 2, centre[1] - h / 2)
    out = cv2.warpAffine(np.ascontiguousarray(im), M, (size, size), flags=cv2.INTER_LINEAR, borderMode=border)
    if mask is not None:
        mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (size, size), flags=cv2.INTER_LINEAR)
    return out, mask

def crop_any(g, im, size, lo, angle):
    """Random square crop (lo..1 of the side), rotation and flip."""
    side = im.shape[0]
    s = g.uniform(lo, 1.0)
    shift = (1 - s) * side / 2
    z = size / (side * s)
    c = (size / 2 + g.uniform(-shift, shift) * z, size / 2 + g.uniform(-shift, shift) * z)
    return warp(im, None, size, g.uniform(-angle, angle), z, c, g.random() < 0.5)[0]

def paste(canvas, layer, mask):
    a = (mask.astype(np.float32) / 255)[..., None]
    return (canvas * (1 - a) + layer * a).astype(np.uint8)

def add_hand(g, canvas, cuts):
    size = canvas.shape[0]
    im, mask = cuts[g.integers(len(cuts))]
    scale = g.uniform(0.6, 1.1) * size / im.shape[0]
    c = (g.uniform(0.25, 0.75) * size, g.uniform(0.65, 0.95) * size)     # comes in from the lower part of the frame
    layer, m = warp(im, mask, size, g.uniform(-60, 60), scale, c, g.random() < 0.5)
    return paste(canvas, layer, m)

def composite(g, it, bg, cuts, size):
    """Item on top of a room/people background (and sometimes a hand behind it). The item is never covered."""
    canvas = crop_any(g, bg, size, 0.6, 8)
    if g.random() < 0.5:
        canvas = cv2.GaussianBlur(canvas, (0, 0), g.uniform(0.5, 2.5))
    if cuts and g.random() < 0.35:
        canvas = add_hand(g, canvas, cuts)
    ys, xs = np.nonzero(it.mask > 127)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    im, mask = it.im[y0:y1, x0:x1], it.mask[y0:y1, x0:x1]
    h, w = im.shape[:2]
    angle = g.uniform(-30, 30)
    cos, sin = abs(np.cos(np.radians(angle))), abs(np.sin(np.radians(angle)))
    bw, bh = w * cos + h * sin, w * sin + h * cos
    scale = g.uniform(0.4, 0.95) * size / max(bw, bh)
    cx = g.uniform(bw * scale / 2, size - bw * scale / 2)
    cy = g.uniform(bh * scale / 2, size - bh * scale / 2)
    layer, m = warp(im, mask, size, angle, scale, (cx, cy), g.random() < 0.5, cv2.BORDER_REPLICATE)
    return paste(canvas, layer, m)

def degrade(g, im):
    """Indoor laptop webcam: low contrast, warm/cool light, blur, low resolution, noise, compression."""
    x = im.astype(np.float32)
    x = (x - x.mean()) * g.uniform(0.6, 1.2) + x.mean() + g.uniform(-40, 40)
    t = g.uniform(-0.15, 0.15)
    x *= np.array([1 + t, 1 + g.uniform(-0.05, 0.05), 1 - t], np.float32)
    x = np.clip(x, 0, 255).astype(np.uint8)
    size = x.shape[0]
    if g.random() < 0.25:
        k = g.uniform(0.4, 0.75)
        x = cv2.resize(cv2.resize(x, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (size, size))
    if g.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), g.uniform(0.4, 1.8))
    if g.random() < 0.4:
        x = np.clip(x + g.normal(0, g.uniform(2, 10), x.shape), 0, 255).astype(np.uint8)
    if g.random() < 0.25:
        x = cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(g.integers(35, 75))])[1], cv2.IMREAD_COLOR)
    return x

def bg_pool(items):
    return [i.im for i in items[3] if i.r["source"] in ("coco", "mit-indoor")] or [i.im for i in items[3]]

train_bg = bg_pool(train_items)

def sample(i, size):
    g = np.random.default_rng()
    y = int(i) % 4                                  # every batch is class-balanced
    it = train_items[y][g.integers(len(train_items[y]))]
    if y == 3:
        x = crop_any(g, it.im, size, 0.6, 15)
        if hand_cut["train"] and g.random() < 0.3:
            x = add_hand(g, x, hand_cut["train"])
    elif it.mask is not None and g.random() < 0.7:
        x = composite(g, it, train_bg[g.integers(len(train_bg))], hand_cut["train"], size)
    else:
        x = crop_any(g, it.im, size, 0.7, 20)
    return degrade(g, x), np.eye(4, dtype=np.float32)[y]

def train_ds(size, batch):
    def f(i):
        x, y = tf.numpy_function(lambda i: sample(i, size), [i], [tf.uint8, tf.float32])
        x.set_shape((size, size, 3)); y.set_shape((4,))
        return x, y
    return (tf.data.Dataset.range(4 * EPOCH_PER_CLASS).map(f, num_parallel_calls=8, deterministic=False)
            .batch(batch, drop_remainder=True).prefetch(4))

# ---------------------------------------------------------------- fixed validation and test sets (320 px squares)
def webcam_set(items, hand_key, per_class, seed):
    g = np.random.default_rng(seed)
    bgs = bg_pool(items)
    xs, ys, src = [], [], []
    for y in range(3):
        cuttable = [i for i in items[y] if i.mask is not None]
        for k in g.permutation(len(cuttable))[:per_class]:
            it = cuttable[k]
            xs.append(degrade(g, composite(g, it, bgs[g.integers(len(bgs))], hand_cut[hand_key], 320)))
            ys.append(y); src.append(it.r["source"])
    for k in g.permutation(len(items[3]))[:per_class]:
        x = crop_any(g, items[3][k].im, 320, 0.7, 10)
        if hand_cut[hand_key] and g.random() < 0.35:
            x = add_hand(g, x, hand_cut[hand_key])
        xs.append(degrade(g, x)); ys.append(3); src.append(items[3][k].r["source"])
    return np.stack(xs), np.array(ys), src

def clean_set(items):
    flat = [i for c in items for i in c]
    return np.stack([i.im for i in flat]), np.array([i.y for i in flat]), [i.r["source"] for i in flat]

SETS = {"clean": clean_set(test_items), "webcam": webcam_set(test_items, "test", 250, 1),
        "people_rooms": (np.stack([load(r) for r in nothing_test]), np.full(len(nothing_test), 3), [r["source"] for r in nothing_test])}
v1, v2 = clean_set(val_items), webcam_set(val_items, "val", 150, 2)
val_x, val_y = np.concatenate([v1[0], v2[0]]), np.concatenate([v1[1], v2[1]])
for k, (x, y, _) in SETS.items():
    print("test set", k, len(x), np.bincount(y, minlength=4))

def resized(x, size, batch=16):   # 64 runs the GPU out of memory after training the big model
    for a in range(0, len(x), batch):
        yield tf.image.resize(tf.cast(x[a:a + batch], tf.float32), (size, size), method="bilinear")

# preview of what the model is trained on, to be looked at
prev = [sample(i, 224)[0] for i in range(48)]
grid = np.concatenate([np.concatenate(prev[a:a + 8], 1) for a in range(0, 48, 8)], 0)
cv2.imwrite(f"{OUT}/train_preview.jpg", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

# ---------------------------------------------------------------- read a tfjs graph model back into TF (old model, float16 check)
from google.protobuf import json_format

def load_tfjs(d):
    mj = json.load(open(f"{d}/model.json"))
    gd = json_format.ParseDict(mj["modelTopology"], tf.compat.v1.GraphDef(), ignore_unknown_fields=True)
    weights = {}
    for group in mj["weightsManifest"]:
        buf = b"".join(open(f"{d}/{p}", "rb").read() for p in group["paths"])
        off = 0
        for w in group["weights"]:
            stored = w.get("quantization", {}).get("dtype", w["dtype"])
            assert "scale" not in w.get("quantization", {}), "only float16 quantization is handled"
            a = np.frombuffer(buf, np.dtype(stored), int(np.prod(w["shape"])), off)
            off += a.nbytes
            weights[w["name"]] = a.astype(w["dtype"]).reshape(w["shape"])
    for node in gd.node:
        if node.name in weights:
            node.attr["value"].tensor.CopyFrom(tf.make_tensor_proto(weights[node.name]))
    wf = tf.compat.v1.wrap_function(lambda: tf.graph_util.import_graph_def(gd, name=""), [])
    name = lambda k: next(iter(mj["signature"][k].values()))["name"]
    return wf.prune(wf.graph.get_tensor_by_name(name("inputs")), wf.graph.get_tensor_by_name(name("outputs")))

def predict(fn, x, size):
    return np.concatenate([np.asarray(fn(b)) for b in resized(x, size)])

# ---------------------------------------------------------------- the old model
old_fn = load_tfjs(f"{OLD}/model")
info = json.load(open(f"{OLD}/samples/keras_preds.json"))
def old_load(path):   # train.py's recipe
    im = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    h, w = tf.shape(im)[0], tf.shape(im)[1]
    s = tf.minimum(h, w)
    im = tf.image.crop_to_bounding_box(im, (h - s) // 2, (w - s) // 2, s, s)
    return tf.image.resize(tf.cast(im, tf.float32), (224, 224), method="bilinear")
got = np.asarray(old_fn(tf.stack([old_load(f"{OLD}/samples/{s['file']}") for s in info])))
diff = np.abs(got - np.array([s["keras_probs"] for s in info])).max()
assert diff < 0.02, f"old model loaded wrongly, max difference {diff}"
print(f"old model loaded: matches its saved Keras answers on {len(info)} images (max difference {diff:.4f})")

PROBS = {"old": {k: predict(old_fn, v[0], 224) for k, v in SETS.items()}}
SIZES = {"old": 224}

# ---------------------------------------------------------------- train
def build(arch, size, weights):
    base = getattr(keras.applications, arch)(input_shape=(size, size, 3), include_top=False, weights=weights,
                                             pooling="avg", include_preprocessing=True)   # raw 0..255 in
    inp = keras.Input((size, size, 3))
    x = base(inp, training=False)                  # batch-norm statistics stay at their ImageNet values
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(len(LABELS), activation="softmax", dtype="float32")(x)
    return keras.Model(inp, out), base

class Deadline(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"  kernel time {(time.time() - T0) / 60:.1f} min", flush=True)
        if time.time() - T0 > S_DEADLINE:
            self.model.stop_training = True

def train_model(tag, arch, size):
    keras.mixed_precision.set_global_policy("mixed_float16" if tf.config.list_physical_devices("GPU") else "float32")
    model, base = build(arch, size, "imagenet")
    batch = 64 if tag == "b0" else 40
    ds = train_ds(size, batch)
    vds = (tf.data.Dataset.from_tensor_slices((val_x, np.eye(4, dtype=np.float32)[val_y]))
           .map(lambda x, y: (tf.image.resize(tf.cast(x, tf.float32), (size, size)), y)).batch(64).cache().prefetch(2))
    ckpt = keras.callbacks.ModelCheckpoint(f"/tmp/{tag}.weights.h5", monitor="val_loss", save_best_only=True,
                                           save_weights_only=True)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    base.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    model.fit(ds, validation_data=vds, epochs=EPOCHS[0], verbose=2, callbacks=[ckpt, Deadline()])

    base.trainable = True
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
    steps = 4 * EPOCH_PER_CLASS // batch
    lr = keras.optimizers.schedules.CosineDecay(2e-4, EPOCHS[1] * steps, alpha=0.05)
    model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=1e-4), loss=loss, metrics=["accuracy"])
    model.fit(ds, validation_data=vds, epochs=EPOCHS[1], verbose=2, callbacks=[ckpt, Deadline()])
    model.load_weights(f"/tmp/{tag}.weights.h5")
    print(tag, "best val loss", ckpt.best)

    keras.mixed_precision.set_global_policy("float32")     # export a plain float32 graph
    plain, _ = build(arch, size, None)
    plain.set_weights(model.get_weights())
    return plain

# ---------------------------------------------------------------- export
VENV = "/tmp/tfjs_venv"
def converter_env():
    # same recipe as train.py: tensorflowjs gets its own python 3.11 venv and a stand-in for decision forests
    if os.path.exists(f"{VENV}/bin/tensorflowjs_converter"):
        return
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
    subprocess.check_call([sys.executable, "-m", "uv", "venv", "--python", "3.11", VENV])
    subprocess.check_call([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", f"{VENV}/bin/python",
                           "tensorflowjs", "tensorflow", "numpy<2", "setuptools<81"])
    os.makedirs("/tmp/stub/tensorflow_decision_forests", exist_ok=True)
    open("/tmp/stub/tensorflow_decision_forests/__init__.py", "w").close()

def flatten_fused_bias(d):
    """The converter folds batch-norm into the convolution and leaves its bias shaped [1,1,1,C].
    TensorFlow rejects that and tfjs's 1x1-conv shortcut gets the wrong shape from it, so make the bias [C]."""
    mj = json.load(open(f"{d}/model.json"))
    nodes = {n["name"]: n for n in mj["modelTopology"]["node"]}
    biases = {n["input"][2] for n in nodes.values() if n["op"] == "_FusedConv2D" and len(n["input"]) > 2}
    fixed = 0
    for w in (w for g in mj["weightsManifest"] for w in g["weights"]):
        if w["name"] in biases and len(w["shape"]) > 1:
            assert np.prod(w["shape"]) == w["shape"][-1], f"unexpected bias shape {w['shape']}"
            w["shape"] = [w["shape"][-1]]
            nodes[w["name"]]["attr"]["value"]["tensor"]["tensorShape"] = {"dim": [{"size": str(w["shape"][0])}]}
            fixed += 1
    json.dump(mj, open(f"{d}/model.json", "w"))
    print("bias constants flattened:", fixed)

def export(tag, model, size):
    sm, d = f"/tmp/saved_{tag}", f"{OUT}/{tag}"
    with contextlib.redirect_stdout(io.StringIO()):
        model.export(sm)
    batch = next(resized(val_x[::37], size, 8))
    a = model(batch, training=False).numpy()
    b = list(tf.saved_model.load(sm).signatures["serving_default"](batch).values())[0].numpy()
    assert np.allclose(a, b, atol=1e-3), "SavedModel differs from Keras model"
    converter_env()
    os.makedirs(d, exist_ok=True)
    subprocess.check_call([f"{VENV}/bin/tensorflowjs_converter", "--input_format=tf_saved_model",
                           "--output_format=tfjs_graph_model", "--signature_name=serving_default",
                           "--saved_model_tags=serve", "--quantize_float16=*", sm, d],
                          env={**os.environ, "PYTHONPATH": "/tmp/stub"})
    flatten_fused_bias(d)
    json.dump({"labels": LABELS, "imageSize": size, "input": "rgb_0_255"}, open(f"{d}/metadata.json", "w"))
    shutil.rmtree(sm)
    return d

# ---------------------------------------------------------------- metrics
def lids(y, p):
    pred, sure = p.argmax(1), p.max(1) >= SURE
    opened = sure & (pred < 3)
    right, wrong = opened & (pred == y), opened & (pred != y)
    return right, wrong, ~opened

def metrics(y, src, p):
    pred = p.argmax(1)
    right, wrong, none = lids(y, p)
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (y, pred), 1)
    out = {"n": len(y), "confusion": cm.tolist(), "class": {}, "source": {}}
    def block(m):
        return {"n": int(m.sum()), "acc": float((pred[m] == y[m]).mean()), "right_lid": float(right[m].mean()),
                "wrong_lid": float(wrong[m].mean()), "no_lid": float(none[m].mean())}
    out["all"] = block(np.ones(len(y), bool))
    for c, n in enumerate(LABELS):
        if (y == c).any():
            out["class"][n] = block(y == c)
    for s in sorted(set(src)):
        for c, n in enumerate(LABELS):
            m = (np.array(src) == s) & (y == c)
            if m.any():
                out["source"][f"{s} / {n}"] = block(m)
    return out

def describe(tag, result):
    out = []
    for k, m in result.items():
        out += [f"== {tag} on {k} ({m['n']} images)",
                f"{'':34s}{'n':>5s} {'correct':>8s} {'right lid':>10s} {'WRONG lid':>10s} {'no lid':>8s}"]
        for label, b in [("all", m["all"])] + list(m["class"].items()) + list(m["source"].items()):
            out.append(f"{label:34s}{b['n']:5d} {b['acc']:8.1%} {b['right_lid']:10.1%} {b['wrong_lid']:10.1%} {b['no_lid']:8.1%}")
        out.append("confusion (rows true, columns predicted: " + ",".join(LABELS) + ")")
        out += ["".join(f"{v:6d}" for v in row) + f"   <- {LABELS[i]}" for i, row in enumerate(m["confusion"])] + [""]
    return "\n".join(out)

def evaluate(tag):
    return {k: metrics(y, src, PROBS[tag][k]) for k, (x, y, src) in SETS.items()}

# ---------------------------------------------------------------- samples for the browser parity check
os.makedirs(f"{OUT}/samples", exist_ok=True)
SAMPLES = []
for k in ("webcam", "clean"):
    x, y, src = SETS[k]
    g = np.random.default_rng(5)
    for c, n in enumerate(LABELS):
        for j, i in enumerate(g.permutation(np.flatnonzero(y == c))[:25]):
            fn = f"{k}_{n}_{j:02d}.png"
            cv2.imwrite(f"{OUT}/samples/{fn}", cv2.cvtColor(x[i], cv2.COLOR_RGB2BGR))
            SAMPLES.append({"file": fn, "set": k, "true": n, "source": src[i], "row": int(i), "probs": {}})

def save_results():
    for s in SAMPLES:
        s["probs"] = {t: [round(float(v), 5) for v in PROBS[t][s["set"]][s["row"]]] for t in PROBS}
    json.dump({"labels": LABELS, "sizes": SIZES, "images": SAMPLES}, open(f"{OUT}/samples/probs.json", "w"))
    res = {t: evaluate(t) for t in PROBS}
    json.dump(res, open(f"{OUT}/eval.json", "w"), indent=1)
    open(f"{OUT}/compare.txt", "w").write("\n".join(describe(t, r) for t, r in res.items()))

save_results()
print(describe("old", evaluate("old")))

for tag, arch, size in MODELS:
    model = train_model(tag, arch, size)
    keras_probs = {k: np.concatenate([model(b, training=False).numpy() for b in resized(v[0], size)]) for k, v in SETS.items()}
    d = export(tag, model, size)
    web = load_tfjs(d)
    PROBS[tag] = {k: predict(web, v[0], size) for k, v in SETS.items()}   # report the float16 web model, not Keras
    SIZES[tag] = size
    flips = sum(int((PROBS[tag][k].argmax(1) != keras_probs[k].argmax(1)).sum()) for k in SETS)
    total = sum(len(v[1]) for v in SETS.values())
    worst = max(float(np.abs(PROBS[tag][k] - keras_probs[k]).max()) for k in SETS)
    mb = sum(os.path.getsize(f) for f in glob.glob(f"{d}/*")) / 1e6
    report = (f"{arch} at {size}px, classes " + ", ".join(LABELS) + "\n"
              f"Web model size: {mb:.1f} MB (float16 weights)\n"
              f"float16 web model vs Keras: top answer differs on {flips} of {total} images, largest probability gap {worst:.3f}\n\n"
              + describe(tag, evaluate(tag)))
    print(report)
    open(f"{d}/report.txt", "w").write(report + "\n")
    save_results()
    del model
    keras.backend.clear_session()

shutil.rmtree(VENV, ignore_errors=True)
print(f"done in {(time.time() - T0) / 60:.1f} min")
