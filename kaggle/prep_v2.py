"""Stage 1 of the v2 waste sorter (CPU or GPU kernel): collect, score, dedupe and split the images. train_v2.py trains on the result.

Outputs in /kaggle/working:
  cache.zip    every candidate as a 320 px centre-square JPEG
  index.csv    one row per candidate: class, source, folder, CLIP score, dup group, split
  sheets/      per folder: kept (top) and dropped (bottom) images with their CLIP score
  prep.txt     counts
"""
import collections, csv, glob, hashlib, io, json, multiprocessing, os, random, re, time, zipfile

LIMIT = 0                  # >0 = smoke run: at most this many candidates per folder
CACHE = 320
OUT = "/kaggle/working"
THRESH = 0.5               # default CLIP "matches its folder" score; train_v2.py may override per folder
NOTHING_THRESH = 0.6
rng = random.Random(7)

# ---------------------------------------------------------------- find the data
def ds(slug):
    hits = glob.glob("/kaggle/input/*/*/" + slug) + glob.glob("/kaggle/input/" + slug)   # no ** walk: 200k files mounted
    assert hits, f"dataset {slug} not attached"
    return hits[0]

def imgs(folder):
    return sorted(p for p in glob.glob(glob.escape(folder) + "/**/*", recursive=True)
                  if p.lower().endswith((".png", ".jpg", ".jpeg")))

AK = ds("recyclable-and-household-waste-classification") + "/images/images"
DTD = ds("describable-textures-dataset-dtd") + "/dtd/images"
SUM = ds("garbage-classification-v2") + "/original"
MOS = ds("garbage-classification") + "/garbage_classification"
TS = ds("waste-classification-data") + "/DATASET"
LEAF = ds("collection-of-different-category-of-leaf-images")
BD = ds("bdwaste-digestible-and-indiges-waste-in-bangladesh") + "/BDWaste"
COCO = ds("coco-2017-dataset") + "/coco2017"
MIT = ds("indoor-scenes-cvpr-2019") + "/indoorCVPR_09/Images"
LFW = ds("lfw-dataset") + "/lfw-deepfunneled/lfw-deepfunneled"
HANDS = ds("hands-and-palm-images-dataset")

# ---------------------------------------------------------------- what train.py (the old model) trained on
OLD_WASTE = {
    "Plastic": ["plastic_water_bottles", "plastic_soda_bottles", "plastic_detergent_bottles",
                "plastic_food_containers", "plastic_shopping_bags", "plastic_trash_bags",
                "disposable_plastic_cutlery", "plastic_straws", "plastic_cup_lids"],
    "Paper": ["newspaper", "office_paper", "magazines", "cardboard_boxes", "cardboard_packaging"],
    "Food": ["food_waste", "eggshells", "coffee_grounds", "tea_bags"],
}
OLD_TEXTURES = ["woven", "marbled", "stratified", "matted", "grooved", "lined", "veined",
                "fibrous", "smeared", "banded", "blotchy", "knitted", "grid", "striped"]
LABELS = ["Plastic", "Paper", "Food", "Nothing"]

def old_split():
    """Replays train.py's selection (seed 42), shuffle for shuffle."""
    r = random.Random(42)
    N, REAL = 400, 0.75
    def pick_waste(folders):
        per = N // len(folders) + 1
        out = []
        for f in folders:
            real, dflt = imgs(f"{AK}/{f}/real_world"), imgs(f"{AK}/{f}/default")
            r.shuffle(real); r.shuffle(dflt)
            k = round(per * REAL)
            out += real[:k] + dflt[:per - k]
        r.shuffle(out)
        return out[:N]
    def pick_textures():
        per = N // len(OLD_TEXTURES) + 1
        out = []
        for t in OLD_TEXTURES:
            files = imgs(f"{DTD}/{t}")
            r.shuffle(files)
            out += files[:per]
        r.shuffle(out)
        return out[:N]
    classes = {c: pick_waste(OLD_WASTE[c]) for c in LABELS[:3]}
    classes["Nothing"] = pick_textures()
    split = {"train": [], "val": [], "test": []}
    for ci, name in enumerate(LABELS):
        files = classes[name]
        n_test, n_val = int(len(files) * 0.15), int(len(files) * 0.15)
        split["test"] += [(p, ci) for p in files[:n_test]]
        split["val"] += [(p, ci) for p in files[n_test:n_test + n_val]]
        split["train"] += [(p, ci) for p in files[n_test + n_val:]]
    for v in split.values():
        r.shuffle(v)
    return split

old = old_split()
old_dir = ds("waste-sorter-train")
taken, checked = collections.Counter(), 0
for p, y in old["test"]:   # runnable check: the old kernel saved copies of its first 20 test files per class
    if taken[y] >= 20:
        continue
    copy = f"{old_dir}/samples/{LABELS[y]}_{taken[y]:02d}{os.path.splitext(p)[1].lower()}"
    assert open(copy, "rb").read() == open(p, "rb").read(), f"old split not reproduced: {copy} != {p}"
    taken[y] += 1; checked += 1
assert checked == 80
old_used = {p for k in ("train", "val") for p, _ in old[k]}
print(f"old split reproduced ({checked}/80 sample files identical); old train+val files: {len(old_used)}")

# ---------------------------------------------------------------- candidates: (path, class, source, folder, unit)
# "unit" keeps photos of the same object/person together when splitting.
cands = []
def add(files, cls, source, folder, cap=None, unit=None):
    files = list(files)
    rng.shuffle(files)
    for p in files[:min(cap or len(files), LIMIT or len(files))]:
        cands.append((p, cls, source, folder, unit(p) if unit else ""))

def burst(p):   # ponytail: consecutive file numbers = same photo session; blocks of 15 stay on one side of the split
    n = re.findall(r"\d+", os.path.basename(p))
    return f"{os.path.dirname(p)}#{int(n[-1]) // 15 if n else 0}"

for cls, folders in OLD_WASTE.items():
    for f in folders:
        add(imgs(f"{AK}/{f}"), cls, "alistairking", f)
for cls, f in [("Plastic", "plastic"), ("Paper", "paper"), ("Paper", "cardboard"), ("Food", "biological")]:
    add(imgs(f"{MOS}/{f}"), cls, "mostafaabla", f)
    add(imgs(f"{SUM}/{f}"), cls, "sumn2u", f)
add(imgs(f"{TS}/TRAIN/O") + imgs(f"{TS}/TEST/O"), "Food", "techsash", "organic", cap=3500)
leaves = imgs(LEAF)
assert len(leaves) > 1000, "leaf images not found"
add(leaves, "Food", "leaves", "leaf", cap=700, unit=burst)
for cls, sub in [("Food", "Digestive/Banana peel"), ("Food", "Digestive/Lemon Peel"), ("Food", "Digestive/Mango Peel"),
                 ("Food", "Digestive/Potato Peel"), ("Food", "Digestive/Egg shell"), ("Food", "Digestive/Shell of Malta_"),
                 ("Food", "Digestive/Sugarcane  husk"), ("Food", "Digestive/Rice"), ("Paper", "Digestive/Paper"),
                 ("Plastic", "Indigestive/Plastic"), ("Plastic", "Indigestive/Polythene"), ("Plastic", "Indigestive/Bottle"),
                 ("Plastic", "Indigestive/Chips  packet")]:
    add(imgs(f"{BD}/{sub}"), cls, "bdwaste", "bd " + " ".join(sub.split("/")[1].split()).lower().strip("_"), unit=burst)

# Nothing: COCO people and rooms with none of the item categories annotated
ITEMS = {"bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
         "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "book", "handbag", "suitcase", "vase"}
ROOM = {"couch", "bed", "tv", "laptop", "chair", "clock", "toilet", "sink", "potted plant", "remote", "keyboard"}
inst = json.load(open(f"{COCO}/annotations/instances_train2017.json"))
cat = {c["id"]: c["name"] for c in inst["categories"]}
seen, big_person = collections.defaultdict(set), collections.defaultdict(float)
size = {i["id"]: (i["width"] * i["height"], i["file_name"]) for i in inst["images"]}
for a in inst["annotations"]:
    seen[a["image_id"]].add(cat[a["category_id"]])
    if cat[a["category_id"]] == "person":
        big_person[a["image_id"]] = max(big_person[a["image_id"]], a["area"] / size[a["image_id"]][0])
people = [f"{COCO}/train2017/{size[i][1]}" for i, s in seen.items() if not s & ITEMS and big_person[i] > 0.08]
rooms = [f"{COCO}/train2017/{size[i][1]}" for i, s in seen.items() if not s & ITEMS and "person" not in s and len(s & ROOM) >= 2]
del inst
add(people, "Nothing", "coco", "coco people", cap=4000)
add(rooms, "Nothing", "coco", "coco rooms", cap=1200)
SKIP_SCENES = {"bakery", "bookstore", "library", "buffet", "deli", "grocerystore", "pantry", "florist", "greenhouse",
               "fastfood_restaurant", "winecellar", "toystore", "restaurant_kitchen"}
for scene in sorted(os.listdir(MIT)):
    if scene not in SKIP_SCENES:
        add(imgs(f"{MIT}/{scene}"), "Nothing", "mit-indoor", "indoor scenes", cap=80)
add(imgs(LFW), "Nothing", "lfw", "faces", cap=600, unit=os.path.dirname)
hand_id = {r["imageName"]: r["id"] for r in csv.DictReader(open(f"{HANDS}/HandInfo.csv"))}
add(imgs(f"{HANDS}/Hands"), "Nothing", "11k-hands", "hands", cap=700, unit=lambda p: "hand" + hand_id[os.path.basename(p)])
have = {c[0] for c in cands}
dtd_all = imgs(DTD)
add([p for p in dtd_all if p not in have], "Nothing", "dtd", "textures", cap=600)
have = {c[0] for c in cands}
for p in sorted(old_used - have):   # every old-model training file must be hashed, so its near-copies stay out of test
    cls = LABELS[3] if p.startswith(DTD) else None
    assert cls or LIMIT, f"old training file missing from candidates: {p}"
    if cls:
        cands.append((p, cls, "dtd", "textures", ""))
print("candidates:", len(cands))

# ---------------------------------------------------------------- CLIP text prompts
P = {
    "plastic_water_bottles": ["a plastic water bottle", "empty plastic water bottles"],
    "plastic_soda_bottles": ["a plastic soda bottle", "plastic soft drink bottles"],
    "plastic_detergent_bottles": ["a plastic detergent bottle", "plastic bottles of cleaning product"],
    "plastic_food_containers": ["a plastic food container", "plastic takeaway boxes"],
    "plastic_shopping_bags": ["a plastic shopping bag", "plastic carrier bags"],
    "plastic_trash_bags": ["a plastic garbage bag", "rolls of plastic bin bags"],
    "disposable_plastic_cutlery": ["disposable plastic forks spoons and knives", "plastic cutlery"],
    "plastic_straws": ["plastic drinking straws", "a drink with a plastic straw"],
    "plastic_cup_lids": ["a plastic cup lid", "a disposable plastic cup with a lid"],
    "newspaper": ["a printed newspaper", "a stack of old newspapers", "a folded newspaper page"],
    "office_paper": ["a sheet of blank white paper", "a stack of printer paper", "crumpled sheets of paper", "printed paper documents"],
    "magazines": ["a printed magazine", "a stack of magazines", "a magazine cover"],
    "cardboard_boxes": ["a cardboard box", "stacked cardboard boxes"],
    "cardboard_packaging": ["cardboard packaging", "a flat brown cardboard box"],
    "food_waste": ["food scraps", "fruit and vegetable peels", "leftover food waste", "kitchen scraps for compost"],
    "eggshells": ["broken eggshells", "eggs and eggshells"],
    "coffee_grounds": ["used coffee grounds", "a pile of ground coffee"],
    "tea_bags": ["a tea bag", "used tea bags"],
    "plastic": ["a plastic bottle", "plastic packaging", "a plastic bag", "a plastic container", "a plastic object"],
    "paper": ["a sheet of paper", "waste paper", "a newspaper or magazine", "paper packaging"],
    "cardboard": ["a cardboard box", "a piece of cardboard"],
    "biological": ["food scraps", "fruit", "vegetables", "fruit peel", "leftover food", "leaves and plant waste"],
    "organic": ["food scraps", "fruit", "vegetables", "fruit peel", "leftover food", "leaves and plant waste"],
    "leaf": ["a single leaf", "a green leaf", "a yellow leaf"],
    "bd banana peel": ["a banana peel"], "bd lemon peel": ["lemon peel"], "bd mango peel": ["mango peel"],
    "bd potato peel": ["potato peels"], "bd egg shell": ["broken eggshells"], "bd shell of malta": ["orange or citrus peel"],
    "bd sugarcane husk": ["sugarcane husk", "plant fibre waste"], "bd rice": ["cooked rice", "leftover rice"],
    "bd paper": ["a piece of paper", "crumpled paper"], "bd plastic": ["a plastic object", "plastic waste"],
    "bd polythene": ["a plastic bag", "polythene"], "bd bottle": ["a plastic bottle"], "bd chips packet": ["a snack packet", "a crisp packet"],
}
DISTRACT = ["a portrait photo of a person", "a person in an office", "an empty office or room interior",
            "a company logo or a text graphic", "a cartoon drawing", "a collage or infographic",
            "a landfill landscape covered in garbage", "a desk with a computer and office supplies"]
NOTHING_POS = ["an empty room indoors", "people indoors", "a person's face", "a portrait photo of a person", "a blank wall",
               "a ceiling with a ceiling fan", "a living room", "an office interior", "a hand", "a plain surface texture"]
NOTHING_NEG = ["a close-up of a plastic bottle", "a sheet of paper or a newspaper held up to the camera", "a cardboard box",
               "a close-up of food", "fruit and vegetables", "a plastic bag", "a magazine or a book", "an outdoor landscape"]
EXTRA = ["a ceiling fan on a ceiling", "a blank wall or a ceiling"]   # used to make sure these backgrounds are picked

# ---------------------------------------------------------------- decode, hash, embed
import cv2
import numpy as np
import torch
from PIL import Image, ImageFile
from transformers import CLIPModel, CLIPProcessor
ImageFile.LOAD_TRUNCATED_IMAGES = True

def phash(rgb):
    d = cv2.dct(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8]
    return np.packbits((d > np.median(d)).ravel()).view(">u8")[0]

def decode(i):
    """One candidate -> (id, 320 px centre-square JPEG, perceptual hash)."""
    try:
        im = Image.open(cands[i][0])
        im.draft("RGB", (CACHE * 2, CACHE * 2))
        if im.mode in ("RGBA", "LA", "P"):   # transparent -> white, as a browser would show it
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        im = im.convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((CACHE, CACHE), Image.BILINEAR)
    except Exception as e:
        print("unreadable:", cands[i][0], e)
        return i, None, None
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=92)
    return i, buf.getvalue(), phash(np.asarray(im))

# decode first, on all cores, before any model is loaded; then embed with nothing else competing for the CPU
cv2.setNumThreads(0)
zf = zipfile.ZipFile(f"{OUT}/cache.zip", "w", zipfile.ZIP_STORED)
hashes = np.zeros(len(cands), np.uint64)
ok = np.zeros(len(cands), bool)
jpgs, T0 = {}, time.time()
with multiprocessing.get_context("fork").Pool(4) as workers:
    for n, (i, jpg, h) in enumerate(workers.imap(decode, range(len(cands)), chunksize=8)):
        if jpg is not None:
            jpgs[i], hashes[i], ok[i] = jpg, h, True
            zf.writestr(f"{i}.jpg", jpg)
        if n % 2000 == 0:
            print(f"decoded {n + 1}/{len(cands)} after {time.time() - T0:.0f} s", flush=True)
zf.close()

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

def pixels(i):
    im = cv2.imdecode(np.frombuffer(jpgs[i], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    x = cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
    return ((x / 255 - MEAN) / STD).transpose(2, 0, 1)

name = "openai/clip-vit-base-patch32"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
model, proc = CLIPModel.from_pretrained(name).eval().to(DEV), CLIPProcessor.from_pretrained(name)
print("CLIP on", DEV, flush=True)

def text_emb(texts):
    with torch.no_grad():
        t = proc(text=["a photo of " + s for s in texts], return_tensors="pt", padding=True).to(DEV)
        e = model.text_projection(model.text_model(**t).pooler_output)
    return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()

emb = np.zeros((len(cands), 512), np.float32)
ids, T0 = sorted(jpgs), time.time()
for a in range(0, len(ids), 64):
    batch = ids[a:a + 64]
    x = torch.from_numpy(np.stack([pixels(i) for i in batch])).to(DEV)
    with torch.no_grad():
        e = model.visual_projection(model.vision_model(pixel_values=x).pooler_output)
    emb[batch] = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
    if a % (64 * 20) == 0:
        print(f"embedded {a + len(batch)}/{len(ids)} after {time.time() - T0:.0f} s", flush=True)

# ---------------------------------------------------------------- score each image against its folder
def softmax_share(rows, pos, neg):
    logits = 100 * emb[rows] @ text_emb(pos + neg).T
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return p[:, :len(pos)].sum(1), [neg[j] for j in p[:, len(pos):].argmax(1)]

score, worst = np.zeros(len(cands)), [""] * len(cands)
by_folder = collections.defaultdict(list)
for i, c in enumerate(cands):
    by_folder[c[3]].append(i)
for folder, rows in by_folder.items():
    pos, neg = (NOTHING_POS, NOTHING_NEG) if cands[rows[0]][1] == "Nothing" else (P[folder], DISTRACT)
    s, w = softmax_share(rows, pos, neg)
    for i, a, b in zip(rows, s, w):
        score[i], worst[i] = a, b
extra = emb @ text_emb(EXTRA).T   # raw similarity to "ceiling fan" / "blank wall"

# ---------------------------------------------------------------- near-duplicates -> groups -> split
parent = list(range(len(cands)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
def union(a, b):
    parent[find(a)] = find(b)

bits = np.unpackbits(hashes[:, None].view(np.uint8), axis=1).astype(np.float32) * 2 - 1   # hamming = (64 - dot) / 2
is_old = np.array([c[0] in old_used for c in cands])
near_old = np.zeros(len(cands), bool)
idx = np.flatnonzero(ok)
B, E, O = bits[idx], emb[idx], is_old[idx]
for a in range(0, len(idx), 2000):
    ham = (64 - B[a:a + 2000] @ B.T) / 2
    cos = E[a:a + 2000] @ E.T
    dup = (ham <= 2) | ((ham <= 6) & (cos >= 0.90)) | (cos >= 0.98)
    for r, c in zip(*np.nonzero(dup)):
        if a + r < c:
            union(idx[a + r], idx[c])
    near_old[idx[a:a + 2000]] = ((((ham <= 10) & (cos >= 0.88)) | (cos >= 0.96)) & O[None, :]).any(1)   # looser net for the fairness rule

units = {}
for i, c in enumerate(cands):
    if c[4]:
        if c[4] in units:
            union(i, units[c[4]])
        units.setdefault(c[4], i)
group = [find(i) for i in range(len(cands))]
old_group = {group[i] for i in range(len(cands)) if near_old[i] or is_old[i]}
classes_in = collections.defaultdict(set)
for i, c in enumerate(cands):
    classes_in[group[i]].add(c[1])

def split_of(g):
    if g in old_group:
        return "train"
    h = int(hashlib.md5(cands[g][0].encode()).hexdigest(), 16) % 100
    return "test" if h < 15 else "val" if h < 30 else "train"

with open(f"{OUT}/index.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("id cls source folder score worst group split near_old mixed fan wall".split())
    for i, c in enumerate(cands):
        if ok[i]:
            w.writerow([i, c[1], c[2], c[3], f"{score[i]:.4f}", worst[i], group[i], split_of(group[i]),
                        int(near_old[i] or is_old[i]), int(len(classes_in[group[i]]) > 1), f"{extra[i, 0]:.4f}", f"{extra[i, 1]:.4f}"])

# ---------------------------------------------------------------- contact sheets and counts
from PIL import ImageDraw
os.makedirs(f"{OUT}/sheets", exist_ok=True)
zf = zipfile.ZipFile(f"{OUT}/cache.zip")
def sheet(folder, kept, dropped):
    T, C = 128, 10
    rows = [rng.sample(kept, min(40, len(kept))), rng.sample(dropped, min(40, len(dropped)))]
    H = [(len(r) + C - 1) // C * (T + 12) for r in rows]
    im = Image.new("RGB", (C * T, H[0] + H[1] + 40), "white")
    d = ImageDraw.Draw(im)
    y = 0
    for title, r, h in zip((f"{folder}: KEPT {len(kept)}", f"{folder}: DROPPED {len(dropped)}"), rows, H):
        d.rectangle([0, y, C * T, y + 19], fill="black"); d.text((4, y + 4), title, fill="white"); y += 20
        for k, i in enumerate(sorted(r, key=lambda i: -score[i])):
            x, yy = k % C * T, y + k // C * (T + 12)
            im.paste(Image.open(io.BytesIO(zf.read(f"{i}.jpg"))).resize((T, T)), (x, yy))
            d.text((x + 2, yy + T), f"{score[i]:.2f} {worst[i][:14]}", fill="black")
        y += h
    im.save(f"{OUT}/sheets/{folder.replace(' ', '_')}.jpg", quality=85)

lines = [f"candidates {len(cands)}, readable {ok.sum()}, old train/val files {is_old.sum()}, "
         f"near-copies of them in other files {(near_old & ~is_old).sum()}",
         f"duplicate groups with >1 image: {sum(v > 1 for v in collections.Counter(group).values())}, "
         f"largest group {max(collections.Counter(group).values())}, images in mixed-class groups "
         f"{sum(len(classes_in[g]) > 1 for g in group)}", "",
         f"{'source':14s} {'folder':28s} {'cand':>6s} {'kept':>6s} (CLIP threshold, before dedupe)"]
counts = collections.Counter((c[2], c[3]) for c in cands)
for folder, rows in sorted(by_folder.items()):
    t = NOTHING_THRESH if cands[rows[0]][1] == "Nothing" else THRESH
    kept = [i for i in rows if ok[i] and score[i] >= t]
    sheet(folder, kept, [i for i in rows if ok[i] and score[i] < t])
    for src in sorted({cands[i][2] for i in rows}):
        lines.append(f"{src:14s} {folder:28s} {counts[src, folder]:6d} {sum(cands[i][2] == src for i in kept):6d}")
nothing = [i for i, c in enumerate(cands) if c[1] == "Nothing" and ok[i] and score[i] >= NOTHING_THRESH]
for k, label in enumerate(("fan", "wall")):
    top = sorted(nothing, key=lambda i: -extra[i, k])[:60]
    sheet(f"top_{label}", top, [])
open(f"{OUT}/prep.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
