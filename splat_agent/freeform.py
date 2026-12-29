"""Free-form agentic 3D scene builder for TwinEarth.ai.

The user writes anything in chat, in English or Hinglish: "ek school
banao ped aur car ke saath", "red helicopter", "castle on a mountain
near a lake". This module understands the objects, counts, colours and
sizes in that sentence and generates a detailed 3D scene of exactly
that, live. It is not limited to the one-tap selected models.
"""
from __future__ import annotations

import base64
import math
import random
import re
import tempfile
from pathlib import Path

from .live_builder import (GREENS, _beam, _bush, _car, _colour, _glass,
                           _jit, _lamp, _leaf, _patch_grid, _person,
                           _quad, _shade, _tree)
from .models12 import Mesh, write_glb, write_ply

# kind -> spoken names (English + Hinglish), longest phrases first.
SYNONYMS = [
    ("pool", ["swimming pool", "swim pool", "pool"]),
    ("station", ["train station", "railway station", "station"]),
    ("airport", ["airport", "hawai adda"]),
    ("field", ["field crop", "crop field", "fasal", "khet", "farm", "field", "crop"]),
    ("building", ["apartment building", "building", "imaarat", "imarat"]),
    ("house", ["house", "home", "ghar", "makaan", "makan", "cottage", "villa", "bungalow"]),
    ("school", ["school", "vidyalaya", "pathshala"]),
    ("hospital", ["hospital", "aspatal", "clinic"]),
    ("office", ["office", "daftar"]),
    ("mall", ["shopping mall", "mall", "market complex"]),
    ("factory", ["factory", "karkhana", "plant building"]),
    ("warehouse", ["warehouse", "godown"]),
    ("hotel", ["hotel", "resort"]),
    ("temple", ["temple", "mandir"]),
    ("church", ["church", "girja"]),
    ("mosque", ["mosque", "masjid"]),
    ("castle", ["castle", "fort", "kila", "qila", "mahal", "palace"]),
    ("tower", ["tower", "minar", "lighthouse"]),
    ("stadium", ["stadium", "maidan stadium"]),
    ("bridge", ["bridge", "pul"]),
    ("village", ["village", "gaon", "gaav"]),
    ("city", ["city", "sheher", "shahar", "town"]),
    ("park", ["park", "bagicha"]),
    ("garden", ["garden", "bagh", "baag"]),
    ("forest", ["forest", "jungle", "jangal", "van"]),
    ("mountain", ["mountain", "pahad", "pahaad", "peak", "hill"]),
    ("lake", ["lake", "jheel", "talab", "pond"]),
    ("river", ["river", "nadi", "stream"]),
    ("street", ["street", "sadak", "road", "gali"]),
    ("terrain", ["terrain", "zameen", "land"]),
    ("tree", ["trees", "tree", "ped", "pedh", "per"]),
    ("plant", ["plants", "plant", "paudha", "poudha"]),
    ("chair", ["chair", "kursi"]),
    ("car", ["cars", "car", "gaadi", "gadi", "jeep"]),
    ("bus", ["bus"]),
    ("truck", ["truck", "lorry"]),
    ("train", ["train", "railgadi", "rail gaadi"]),
    ("boat", ["boat", "naav", "nao", "ship", "jahaj paani wala"]),
    ("helicopter", ["helicopter", "chopper"]),
    ("airplane", ["airplane", "aeroplane", "plane", "jahaz", "hawai jahaz", "jet"]),
    ("rocket", ["rocket"]),
    ("robot", ["robot"]),
    ("table", ["table", "mez", "desk"]),
    ("sofa", ["sofa", "couch"]),
    ("bed", ["bed", "bistar", "palang"]),
    ("lamp", ["street light", "lamp", "light pole", "batti"]),
    ("fountain", ["fountain", "fawwara", "fuwara"]),
    ("person", ["person", "aadmi", "admi", "man", "woman", "ladka", "ladki", "people", "log"]),
    ("dog", ["dog", "kutta", "puppy"]),
    ("elephant", ["elephant", "haathi", "hathi"]),
    ("horse", ["horse", "ghoda"]),
    ("cow", ["cow", "gaay", "gai"]),
    ("cake", ["birthday cake", "chocolate cake", "strawberry cake",
              "vanilla cake", "cake", "kek", "janamdin cake"]),
    ("pizza", ["pizza", "piza"]),
    ("burger", ["burger", "hamburger"]),
    ("icecream", ["ice cream", "icecream", "kulfi"]),
    ("cup", ["coffee cup", "tea cup", "cup", "chai ka cup", "mug", "glass"]),
    ("bottle", ["bottle", "botal", "water bottle"]),
    ("apple", ["apple", "seb", "fruit", "phal", "mango", "aam", "banana",
               "kela", "orange fruit", "santra"]),
    ("flower", ["flower", "phool", "rose", "gulab", "lotus", "kamal",
                "sunflower", "surajmukhi", "bouquet", "guldasta"]),
    ("laptop", ["laptop", "notebook computer", "computer"]),
    ("phone", ["smartphone", "mobile phone", "phone", "mobile"]),
    ("camera", ["camera", "dslr"]),
    ("watch", ["wrist watch", "watch", "ghadi", "smartwatch"]),
    ("clock", ["wall clock", "clock", "ghanta ghar clock"]),
    ("book", ["book", "kitab", "kitaab", "novel", "notebook"]),
    ("tv", ["television", "tv", "monitor", "screen"]),
    ("fridge", ["refrigerator", "fridge"]),
    ("fan", ["ceiling fan", "table fan", "fan", "pankha"]),
    ("guitar", ["guitar", "gitaar"]),
    ("piano", ["piano", "keyboard instrument", "harmonium"]),
    ("drum", ["drum", "dhol", "tabla"]),
    ("bicycle", ["bicycle", "cycle", "saikal", "bike cycle"]),
    ("motorcycle", ["motorcycle", "motorbike", "bike", "scooter",
                    "scooty"]),
    ("shoe", ["shoes", "shoe", "joota", "juta", "sneaker", "chappal",
              "sandal"]),
    ("hat", ["hat", "cap", "topi", "pagdi", "turban"]),
    ("bag", ["backpack", "school bag", "bag", "basta", "handbag",
             "suitcase", "briefcase"]),
    ("umbrella", ["umbrella", "chhata", "chata"]),
    ("gift", ["gift box", "gift", "tohfa", "present box"]),
    ("balloon", ["balloon", "gubbara", "gubara"]),
    ("kite", ["kite", "patang"]),
    ("trophy", ["trophy", "cup trophy", "medal"]),
    ("crown", ["crown", "taj", "mukut"]),
    ("diamond", ["diamond", "heera", "gem", "ratna"]),
    ("snowman", ["snowman", "barf ka aadmi"]),
    ("cat", ["cat", "billi", "kitten"]),
    ("fish", ["fish", "machli", "machhli", "shark", "whale"]),
    ("bird", ["bird", "chidiya", "chidya", "parrot", "tota", "peacock",
              "mor", "owl", "ullu", "penguin", "duck", "batakh"]),
    ("butterfly", ["butterfly", "titli", "titali"]),
    ("lion", ["lion", "sher", "tiger", "bagh", "cheetah"]),
    ("monkey", ["monkey", "bandar"]),
    ("turtle", ["turtle", "kachhua", "kachua"]),
    ("snake", ["snake", "saanp", "sap", "cobra", "naag"]),
    ("egg", ["egg", "anda", "ande"]),
    ("candle", ["candle", "mombatti", "diya", "deepak", "lamp diya"]),
    ("key", ["key", "chabi", "chaabi"]),
    ("sword", ["sword", "talwar", "talwaar"]),
    ("shield", ["shield", "dhal", "dhaal"]),
    ("cricket_bat", ["cricket bat", "bat", "balla"]),
    ("football", ["football", "soccer ball"]),
    ("tennis", ["tennis racket", "racket", "badminton racket"]),
    ("toothbrush", ["toothbrush", "brush"]),
    ("soap", ["soap", "sabun"]),
    ("toilet", ["toilet", "commode"]),
    ("bathtub", ["bathtub", "bath tub"]),
    ("wardrobe", ["wardrobe", "almari", "almirah", "cupboard"]),
    ("shelf", ["bookshelf", "shelf", "rack"]),
    ("oven", ["oven", "microwave", "stove", "chulha", "gas stove"]),
    ("washing_machine", ["washing machine"]),
    ("air_conditioner", ["air conditioner", "ac", "split ac"]),
    ("bulb", ["bulb", "light bulb", "led bulb"]),
    ("tent", ["tent", "tamboo", "camp tent"]),
    ("swing", ["swing", "jhoola", "jhula"]),
    ("slide", ["playground slide", "slide", "fislan patti"]),
    ("wheelchair", ["wheelchair"]),
    ("stethoscope", ["stethoscope"]),
    ("syringe", ["syringe", "injection"]),
    ("microscope", ["microscope", "khurdbeen"]),
    ("telescope", ["telescope", "doorbeen"]),
    ("satellite", ["satellite", "upgrah"]),
    ("submarine", ["submarine", "pandubbi"]),
    ("tank_vehicle", ["army tank", "tank"]),
    ("tractor", ["tractor", "traiktar"]),
    ("bullock_cart", ["bullock cart", "bailgadi", "thela", "rickshaw",
                      "auto rickshaw", "auto"]),
    ("box", ["box", "dabba", "cube"]),
    ("cylinder", ["cylinder"]),
    ("sphere", ["sphere", "ball", "gola"]),
    ("cone", ["cone"]),
]

LABELS = {kind: kind.replace("_", " ") for kind, _ in SYNONYMS}
LABELS.update({"field": "field crop", "pool": "swimming pool",
               "station": "train station", "generic": "described object",
               "icecream": "ice cream", "cricket_bat": "cricket bat",
               "tank_vehicle": "army tank", "bullock_cart": "cart",
               "washing_machine": "washing machine",
               "air_conditioner": "air conditioner"})

COLORS = {
    "red": "c0392b", "lal": "c0392b", "laal": "c0392b",
    "blue": "2471a3", "neela": "2471a3", "nila": "2471a3",
    "green": "229954", "hara": "229954", "hari": "229954",
    "yellow": "d4ac0d", "peela": "d4ac0d", "pila": "d4ac0d",
    "white": "f2f3f4", "safed": "f2f3f4",
    "black": "212121", "kala": "212121", "kali": "212121",
    "orange": "e67e22", "narangi": "e67e22",
    "pink": "e84393", "gulabi": "e84393",
    "purple": "7d3c98", "baingani": "7d3c98",
    "brown": "7b4a2b", "bhoora": "7b4a2b",
    "grey": "808b96", "gray": "808b96",
    "golden": "c9a227", "sunehra": "c9a227", "gold": "c9a227",
    "teal": "148f77", "maroon": "7b241c",
    "chocolate": "5a3421", "strawberry": "e84393", "vanilla": "f3e5c3",
    "cream": "f7ecd2", "silver": "b8c0c8", "cyan": "17a2b8",
    "magenta": "c2188b", "lime": "8bc34a", "navy": "1b2a6b",
}
COLOR_NAMES = {}
for _name, _hex in COLORS.items():
    COLOR_NAMES.setdefault(_hex, _name)

COUNT_WORDS = {"ek": 1, "one": 1, "a": 1, "an": 1, "do": 2, "two": 2,
               "teen": 3, "three": 3, "char": 4, "chaar": 4, "four": 4,
               "paanch": 5, "panch": 5, "five": 5, "chhe": 6, "six": 6,
               "saat": 7, "seven": 7, "aath": 8, "eight": 8, "nau": 9,
               "nine": 9, "das": 10, "ten": 10, "kuch": 3, "some": 3,
               "many": 6, "bahut": 6, "bohot": 6, "sare": 5, "saare": 5}

STOP_SUBJECT = {
    "build", "make", "create", "generate", "design", "banao", "bana",
    "banaao", "banado", "do", "karo", "kar", "please", "ek", "one", "a",
    "an", "the", "mera", "meri", "mere", "my", "mujhe", "chahiye", "3d",
    "model", "models", "scene", "kuch", "something", "anything", "nice",
    "accha", "acha", "achha", "sundar", "beautiful", "advance",
    "advanced", "real", "realistic", "jaisa", "jaisi", "wala", "wali",
    "ke", "ka", "ki", "ko", "me", "mein", "par", "aur", "and", "with",
    "saath", "sath", "bhi", "hi", "to", "of", "for", "from", "my",
    "description", "described", "jo", "bola", "hai", "ho", "dikhao",
    "show", "give", "de", "dijiye", "bhai", "sir", "please",
}


def _segment_before(text, start):
    cut = max(text.rfind(",", 0, start), text.rfind(" aur ", 0, start),
              text.rfind(" and ", 0, start), text.rfind(" with ", 0, start),
              text.rfind(" saath", 0, start), text.rfind(";", 0, start))
    return text[cut + 1:start]


def parse_description(text):
    """Understand objects, counts, colours and sizes from one sentence."""
    low = " " + re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()) + " "
    low = re.sub(r"\s+", " ", low)
    candidates = []
    for kind, names in SYNONYMS:
        for name in names:
            for m in re.finditer(r"\b" + re.escape(name) + r"s?\b", low):
                candidates.append((m.start(), m.end(), kind, name))
    # Longest phrase wins where mentions overlap (train station > train).
    accepted = []
    for cand in sorted(candidates, key=lambda c: (-(c[1] - c[0]), c[0])):
        if any(cand[0] < a[1] and cand[1] > a[0] for a in accepted):
            continue
        accepted.append(cand)
    accepted.sort()
    objects = []
    for start, end, kind, _name in accepted:
        before = _segment_before(low, start)
        after = low[end:end + 28]
        if re.search(r"\b(bina|without|no|not|nahi|nahin)\s*$", before.strip() + " "):
            continue
        if re.search(r"\b(bina|without)\b[^,]*$", before):
            continue
        count = 1
        tail = before.strip().split()[-5:]
        for tok in reversed(tail):
            if tok.isdigit():
                count = int(tok)
                break
            if tok in COUNT_WORDS and tok not in ("a", "an"):
                count = COUNT_WORDS[tok]
                break
            if tok in COLORS or tok in ("bada", "badi", "big", "huge",
                                       "chhota", "choti", "small", "tall",
                                       "uncha", "unchi", "sundar", "nice"):
                continue
            break
        if kind in ("tree", "plant", "person", "car") and re.search(
                r"\b(trees|plants|cars|people|log)\b", low[start:end + 2]):
            count = max(count, 3)
        color = None
        near_before = " ".join(before.strip().split()[-4:])
        near = near_before + " " + " ".join(after.strip().split()[:3])
        found = [(abs(near.find(w) - len(near_before)), w)
                 for w in COLORS if re.search(r"\b" + w + r"\b", near)]
        if found:
            color = COLORS[min(found)[1]]
        scale = 1.0
        if re.search(r"\b(bada|badi|big|huge|vishal|large|tall|uncha|unchi)\b",
                     " ".join(before.strip().split()[-4:])):
            scale = 1.35
        if re.search(r"\b(chhota|choti|small|little|tiny)\b",
                     " ".join(before.strip().split()[-4:])):
            scale = 0.65
        objects.append({"kind": kind, "label": LABELS[kind],
                        "count": max(1, min(12, count)),
                        "color": color, "scale": scale})
    # Merge repeats of the same kind, colour and size.
    merged = []
    for obj in objects:
        same = next((o for o in merged
                     if o["kind"] == obj["kind"]
                     and o["color"] == obj["color"]
                     and o["scale"] == obj["scale"]), None)
        if same:
            same["count"] = min(12, same["count"] + obj["count"])
        else:
            merged.append(dict(obj))
    if merged:
        # A mixed sentence ("school and a zorblax") keeps the unknown
        # part too, as its own generic model beside the known ones.
        known_names = [name for _k, names in SYNONYMS for name in names]
        for seg in re.split(r"\s+(?:and|aur|with|saath|sath)\s+|,|;", low):
            if any(re.search(r"\b" + re.escape(n) + r"s?\b", seg)
                   for n in known_names):
                continue
            words = [w for w in seg.split()
                     if w not in STOP_SUBJECT and w not in COLORS
                     and w not in COUNT_WORDS and not w.isdigit()]
            if words:
                merged.append({
                    "kind": "generic", "label": " ".join(words[:4]),
                    "count": 1,
                    "color": next((COLORS[w] for w in seg.split()
                                   if w in COLORS), None),
                    "scale": 1.0})
        return merged[:10]
    # Unknown subject: still build what was said, as a stylised object
    # named by the user's own words, never a selected sample instead and
    # never a refusal. Several unknown things in one sentence each get
    # their own model in the same scene.
    def _generic_from(segment):
        words = [w for w in segment.split()
                 if w not in STOP_SUBJECT and w not in COLORS
                 and w not in COUNT_WORDS and not w.isdigit()]
        if not words:
            return None
        count = 1
        for tok in segment.split():
            if tok.isdigit():
                count = int(tok)
            elif tok in COUNT_WORDS and tok not in ("a", "an"):
                count = COUNT_WORDS[tok]
        color = next((COLORS[w] for w in segment.split() if w in COLORS),
                     None)
        scale = 1.35 if re.search(r"\b(bada|badi|big|huge|tall)\b",
                                  segment) else 1.0
        if re.search(r"\b(chhota|choti|small|little)\b", segment):
            scale = 0.65
        return {"kind": "generic", "label": " ".join(words[:4]),
                "count": max(1, min(12, count)), "color": color,
                "scale": scale}

    segments = [seg for seg in re.split(
        r"\s+(?:and|aur|with|saath|sath)\s+|,|;", low) if seg.strip()]
    generics = [g for g in (_generic_from(seg) for seg in segments) if g]
    if generics:
        return generics[:8]
    return []


def describe_objects(objects):
    parts = []
    for o in objects:
        color = ""
        if o.get("color"):
            color = COLOR_NAMES.get(o["color"], "") + " "
        parts.append(f"{o.get('count', 1)} {color}{o.get('label', o['kind'])}")
    return ", ".join(parts)


# ------------------------------------------------------------- geometry
FOOTPRINT = {
    "building": (26, 20), "house": (14, 12), "school": (34, 22),
    "hospital": (36, 24), "office": (26, 20), "mall": (42, 28),
    "factory": (40, 28), "warehouse": (38, 26), "hotel": (28, 22),
    "temple": (26, 26), "church": (24, 34), "mosque": (30, 30),
    "castle": (44, 40), "tower": (14, 14), "station": (52, 30),
    "airport": (70, 46), "stadium": (64, 48), "bridge": (64, 22),
    "village": (64, 52), "city": (76, 56), "park": (52, 40),
    "garden": (40, 32), "forest": (56, 44), "mountain": (62, 50),
    "lake": (48, 34), "river": (70, 24), "pool": (26, 18),
    "field": (56, 38), "street": (72, 34), "terrain": (64, 50),
    "tree": (10, 10), "plant": (4, 4), "chair": (4, 4), "car": (6, 4),
    "bus": (12, 5), "truck": (11, 5), "train": (44, 10),
    "boat": (16, 7), "helicopter": (18, 18), "airplane": (34, 30),
    "rocket": (12, 12), "robot": (7, 7), "table": (5, 4),
    "sofa": (6, 4), "bed": (6, 5), "lamp": (3, 3),
    "fountain": (14, 14), "person": (2, 2), "dog": (4, 3),
    "elephant": (10, 6), "horse": (7, 4), "cow": (7, 4),
    "box": (6, 6), "cylinder": (6, 6), "sphere": (7, 7),
    "cone": (7, 7), "generic": (14, 14),
    "cake": (12, 12), "pizza": (12, 12), "burger": (9, 9),
    "icecream": (6, 6), "cup": (7, 7), "bottle": (6, 6),
    "apple": (7, 7), "flower": (8, 8), "laptop": (11, 9),
    "phone": (6, 9), "camera": (10, 8), "watch": (8, 8),
    "clock": (10, 5), "book": (9, 11), "tv": (16, 6),
    "fridge": (10, 9), "fan": (12, 12), "guitar": (8, 16),
    "piano": (18, 10), "drum": (10, 10), "bicycle": (16, 6),
    "motorcycle": (15, 6), "shoe": (11, 6), "hat": (9, 9),
    "bag": (10, 8), "umbrella": (14, 14), "gift": (10, 10),
    "balloon": (8, 8), "kite": (12, 12), "trophy": (8, 8),
    "crown": (10, 10), "diamond": (9, 9), "snowman": (10, 10),
    "cat": (8, 5), "fish": (13, 6), "bird": (8, 6),
    "butterfly": (11, 8), "lion": (13, 7), "monkey": (8, 6),
    "turtle": (11, 9), "snake": (14, 10), "egg": (7, 7),
    "candle": (7, 7), "key": (12, 6), "sword": (5, 17),
    "shield": (10, 5), "cricket_bat": (6, 16), "football": (9, 9),
    "tennis": (8, 15), "toothbrush": (4, 14), "soap": (10, 7),
    "toilet": (9, 12), "bathtub": (17, 9), "wardrobe": (16, 8),
    "shelf": (16, 7), "oven": (12, 10), "washing_machine": (11, 10),
    "air_conditioner": (17, 7), "bulb": (7, 7), "tent": (20, 17),
    "swing": (18, 9), "slide": (10, 20), "wheelchair": (11, 12),
    "stethoscope": (11, 11), "syringe": (5, 16),
    "microscope": (10, 10), "telescope": (14, 8),
    "satellite": (20, 10), "submarine": (30, 9),
    "tank_vehicle": (22, 12), "tractor": (18, 10),
    "bullock_cart": (17, 9),
}


def _c(hex_value, default):
    return _colour(hex_value) if hex_value else default


def _windows(m, x, y, w, d, h, floors, rng, lit=0.25):
    cols = max(3, min(12, round(w / 3.0)))
    fh = h / max(1, floors)
    for f in range(floors):
        z = fh * (f + 0.55)
        for i in range(cols):
            wx = x - w / 2 + w * (i + 0.5) / cols
            for s in (-1, 1):
                m.box(wx, y + s * (d / 2 + 0.04), z, w / cols * 0.58, 0.1,
                      fh * 0.54, _glass(rng, lit))
        side = max(2, min(8, round(d / 3.0)))
        for i in range(side):
            wy = y - d / 2 + d * (i + 0.5) / side
            for s in (-1, 1):
                m.box(x + s * (w / 2 + 0.04), wy, z, 0.1, d / side * 0.55,
                      fh * 0.54, _glass(rng, lit))


def _roof(m, x, y, w, d, z, h, colour):
    ov = 0.5
    _quad(m, [(x - w / 2 - ov, y - d / 2 - ov, z),
              (x + w / 2 + ov, y - d / 2 - ov, z),
              (x + w / 2 + ov, y, z + h), (x - w / 2 - ov, y, z + h)],
          colour)
    _quad(m, [(x + w / 2 + ov, y + d / 2 + ov, z),
              (x - w / 2 - ov, y + d / 2 + ov, z),
              (x - w / 2 - ov, y, z + h), (x + w / 2 + ov, y, z + h)],
          _shade(colour, 0.92))
    m.add([(x - w / 2, y - d / 2, z), (x - w / 2, y + d / 2, z),
           (x - w / 2, y, z + h)], [(0, 1, 2)], _shade(colour, 1.15),
          flat=True)
    m.add([(x + w / 2, y + d / 2, z), (x + w / 2, y - d / 2, z),
           (x + w / 2, y, z + h)], [(0, 1, 2)], _shade(colour, 1.15),
          flat=True)
    m.box(x, y, z + h + 0.06, w + 1.1, 0.35, 0.16, _shade(colour, 0.8))


def _block(m, x, y, w, d, h, wall, trim, rng, floors=None, roof="flat",
           sign=None, roof_color=(0.44, 0.4, 0.37)):
    floors = floors or max(1, round(h / 3.1))
    m.box(x, y, h / 2, w, d, h, wall)
    m.box(x, y, 0.35, w + 0.35, d + 0.35, 0.7, _shade(wall, 0.82))
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.box(x + sx * w / 2, y + sy * d / 2, h / 2, 0.5, 0.5, h,
                  _shade(wall, 0.88))
    _windows(m, x, y, w, d, h, floors, rng)
    if roof == "gable":
        _roof(m, x, y, w, d, h, max(2.0, d * 0.24), roof_color)
    else:
        m.box(x, y, h + 0.18, w + 0.5, d + 0.5, 0.36, roof_color)
        m.box(x - w * 0.25, y + d * 0.2, h + 1.1, w * 0.24, d * 0.28, 1.9,
              _shade(wall, 0.92))
        m.cylinder(x + w * 0.3, y + d * 0.24, h + 0.35, 1.3, 1.9,
                   (0.16, 0.16, 0.18), seg=14)
        for i in range(3):
            m.box(x - w * 0.32 + i * w * 0.16, y - d * 0.28, h + 0.8,
                  1.5, 1.0, 1.0, (0.7, 0.72, 0.74))
    # Entrance, canopy, steps, sign band.
    m.box(x, y - d / 2 - 0.07, 1.55, min(4.2, w * 0.2), 0.14, 3.1,
          (0.12, 0.2, 0.28))
    m.box(x, y - d / 2 - 1.15, 3.35, min(7.0, w * 0.34), 2.3, 0.22, trim)
    for sx in (-1, 1):
        m.cylinder(x + sx * min(3.1, w * 0.15), y - d / 2 - 2.0, 0, 0.13,
                   3.25, trim, seg=9)
    for i in range(3):
        m.box(x, y - d / 2 - 1.1 - i * 0.55, 0.1, min(6.0, w * 0.3),
              0.55, 0.2 - i * 0.05, (0.68, 0.68, 0.66))
    if sign:
        m.box(x, y - d / 2 - 0.1, h - 0.85, w * 0.62, 0.16, 1.15, sign)
        for i in range(7):
            m.box(x - w * 0.24 + i * w * 0.08, y - d / 2 - 0.22, h - 0.85,
                  w * 0.045, 0.06, 0.62, (0.96, 0.96, 0.94))
    return floors


def _trees_around(m, x, y, w, d, rng, n=5, s=0.8):
    spots = [(-w / 2 - 3, -d / 2 + 2), (w / 2 + 3, -d / 2 + 2),
             (-w / 2 - 3, d / 2 - 2), (w / 2 + 3, d / 2 - 2),
             (-w * 0.3, -d / 2 - 4), (w * 0.3, -d / 2 - 4),
             (0, d / 2 + 4)]
    for dx, dy in spots[:n]:
        _tree(m, x + dx, y + dy, s * rng.uniform(0.8, 1.05), rng,
              clusters=26)


def _ellipse(m, x, y, rx, ry, z, colour, seg=36):
    pts = [(x, y, z)]
    for i in range(seg):
        a = 2 * math.pi * i / seg
        pts.append((x + rx * math.cos(a), y + ry * math.sin(a), z))
    faces = [(0, 1 + i, 1 + (i + 1) % seg) for i in range(seg)]
    m.add(pts, faces, colour, flat=True)


def _obj_building_like(kind, m, x, y, s, color, rng):
    accent = _c(color, None)
    if kind == "school":
        wall, trim = (0.9, 0.84, 0.7), accent or (0.2, 0.45, 0.62)
        _block(m, x, y, 30 * s, 17 * s, 12.4 * s, wall, trim, rng,
               floors=4, roof="gable", sign=trim)
        _block(m, x - 20 * s, y + 2 * s, 13 * s, 14 * s, 9.3 * s,
               _shade(wall, 0.96), trim, rng, floors=3)
        _block(m, x + 20 * s, y + 2 * s, 13 * s, 14 * s, 9.3 * s,
               _shade(wall, 0.96), trim, rng, floors=3)
        _beam(m, (x, y - 13 * s, 0), (x, y - 13 * s, 9 * s), 0.09,
              (0.75, 0.76, 0.78), seg=8)
        _quad(m, [(x, y - 13 * s, 9 * s), (x + 3.4 * s, y - 13 * s, 8.5 * s),
                  (x + 3.4 * s, y - 13 * s, 7.3 * s),
                  (x, y - 13 * s, 7.5 * s)], (0.9, 0.5, 0.15), double=True)
        m.box(x, y - 20 * s, 0.05, 34 * s, 11 * s, 0.1, (0.35, 0.58, 0.32))
        for dx in (-10, 0, 10):
            _person(m, x + dx * s, y - 19 * s, rng)
        _trees_around(m, x, y, 48 * s, 20 * s, rng, n=6)
        return ["school blocks with sign band, flag and playground"]
    if kind == "hospital":
        wall, trim = (0.94, 0.95, 0.96), accent or (0.75, 0.18, 0.16)
        _block(m, x, y, 32 * s, 19 * s, 21.7 * s, wall, (0.55, 0.62, 0.68),
               rng, floors=7, sign=trim)
        # Red cross on the front and roof.
        m.box(x, y - 9.72 * s, 18.6 * s, 1.1 * s, 0.18, 3.6 * s, trim)
        m.box(x, y - 9.72 * s, 18.6 * s, 3.6 * s, 0.18, 1.1 * s, trim)
        m.box(x + 9 * s, y, 22.35 * s, 1.0 * s, 3.4 * s, 0.18, trim)
        m.box(x + 9 * s, y, 22.35 * s, 3.4 * s, 1.0 * s, 0.18, trim)
        _car(m, x - 10 * s, y - 15 * s, 0, (0.95, 0.95, 0.95), rng)
        m.box(x - 10 * s, y - 15.95 * s, 1.05, 2.6, 0.08, 0.5, trim)
        _trees_around(m, x, y, 36 * s, 22 * s, rng, n=5)
        return ["hospital tower, red cross, entrance and ambulance"]
    if kind == "mall":
        trim = accent or (0.55, 0.3, 0.62)
        _block(m, x, y, 40 * s, 24 * s, 12.4 * s, (0.78, 0.74, 0.7), trim,
               rng, floors=4, sign=trim)
        for i in range(8):
            m.box(x - 17.5 * s + i * 5 * s, y - 12.1 * s, 2.2 * s,
                  4.2 * s, 0.14, 4.0 * s, _glass(rng, 0.5))
            _quad(m, [(x - 19.4 * s + i * 5 * s, y - 12 * s, 4.5 * s),
                      (x - 15.6 * s + i * 5 * s, y - 12 * s, 4.5 * s),
                      (x - 15.6 * s + i * 5 * s, y - 14 * s, 3.9 * s),
                      (x - 19.4 * s + i * 5 * s, y - 14 * s, 3.9 * s)],
                  _jit(rng, trim, 0.12), double=True)
        for i, dx in enumerate((-15, -5, 6, 16)):
            _car(m, x + dx * s, y - 19 * s, 0 if i % 2 else math.pi,
                 rng.choice([(0.85, 0.85, 0.87), (0.65, 0.15, 0.12),
                             (0.15, 0.3, 0.6)]), rng)
        return ["mall glass shopfronts, awnings, sign and parking"]
    if kind == "factory":
        trim = accent or (0.3, 0.42, 0.5)
        _block(m, x - 6 * s, y, 30 * s, 20 * s, 11 * s, (0.72, 0.7, 0.66),
               trim, rng, floors=3, roof="gable", sign=trim)
        for dx in (14, 19):
            m.cylinder(x + dx * s, y + 5 * s, 0, 1.5 * s, 24 * s,
                       (0.62, 0.4, 0.32), seg=16, r2=1.15 * s)
            m.cylinder(x + dx * s, y + 5 * s, 21 * s, 1.55 * s, 1.2 * s,
                       (0.8, 0.25, 0.2), seg=16, r2=1.35 * s)
            for k in range(5):
                m.sphere(x + (dx + k * 1.3) * s, y + 5 * s,
                         (25 + k * 1.7) * s, (1.1 + k * 0.45) * s,
                         (1.1 + k * 0.45) * s, (0.8 + k * 0.3) * s,
                         (0.88, 0.9, 0.92), seg=10, rings=7)
        for dx in (12, 18):
            m.cylinder(x + dx * s, y - 7 * s, 0, 2.6 * s, 7 * s,
                       (0.78, 0.8, 0.82), seg=18)
            m.sphere(x + dx * s, y - 7 * s, 7 * s, 2.6 * s, 2.6 * s,
                     1.2 * s, (0.68, 0.7, 0.72), seg=16, rings=8)
        _truck(m, x - 8 * s, y - 16 * s, s, color, rng)
        return ["factory hall, chimneys, storage tanks and truck"]
    if kind == "warehouse":
        trim = accent or (0.35, 0.45, 0.52)
        _block(m, x, y, 36 * s, 22 * s, 10 * s, (0.76, 0.74, 0.7), trim,
               rng, floors=2, roof="gable", sign=trim)
        for i in range(4):
            dx = -13.5 + i * 9
            m.box(x + dx * s, y - 11.1 * s, 2.6 * s, 6.4 * s, 0.16,
                  5.2 * s, (0.55, 0.58, 0.6))
            for k in range(5):
                m.box(x + dx * s, y - 11.22 * s, (0.7 + k) * s, 6.4 * s,
                      0.06, 0.12, (0.42, 0.45, 0.47))
            m.box(x + dx * s, y - 14.5 * s, 0.55 * s, 5.6 * s, 3.4 * s,
                   1.1 * s, (0.62, 0.62, 0.6))
        _truck(m, x + 6 * s, y - 18 * s, s, color, rng)
        return ["warehouse shed, shutter doors, loading bays and truck"]
    if kind == "hotel":
        trim = accent or (0.62, 0.45, 0.2)
        _block(m, x, y, 24 * s, 18 * s, 34.1 * s, (0.88, 0.84, 0.76), trim,
               rng, floors=11, sign=trim)
        for f in range(1, 11):
            for i in range(5):
                wx = x - 9.6 * s + i * 4.8 * s
                m.box(wx, y - 9.85 * s, f * 3.1 * s + 0.3, 3.6 * s,
                      1.7 * s, 0.16, (0.8, 0.76, 0.68))
                m.box(wx, y - 10.65 * s, f * 3.1 * s + 0.85, 3.6 * s,
                      0.08, 1.0 * s, trim)
        _ellipse(m, x, y - 16 * s, 7 * s, 4.5 * s, 0.08, (0.3, 0.52, 0.68))
        _car(m, x - 11 * s, y - 15 * s, 0, (0.16, 0.16, 0.18), rng)
        _trees_around(m, x, y, 28 * s, 20 * s, rng, n=5)
        return ["hotel tower, balconies, sign, fountain court and car"]
    if kind == "office":
        trim = accent or (0.18, 0.38, 0.5)
        _block(m, x, y, 24 * s, 18 * s, 40.3 * s, (0.62, 0.7, 0.76), trim,
               rng, floors=13, sign=trim)
        _trees_around(m, x, y, 28 * s, 20 * s, rng, n=5)
        return ["glass office tower with sign and plaza trees"]
    # Generic detailed building.
    trim = accent or (0.32, 0.42, 0.48)
    _block(m, x, y, 24 * s, 18 * s, 37.2 * s, (0.82, 0.79, 0.72), trim,
           rng, floors=12, sign=trim)
    _trees_around(m, x, y, 28 * s, 20 * s, rng, n=6)
    for dx in (-9, 8):
        _car(m, x + dx * s, y - 15 * s, 0,
             rng.choice([(0.85, 0.85, 0.87), (0.16, 0.16, 0.18)]), rng)
    return ["detailed building, windows, entrance, trees and cars"]


def _obj_house(m, x, y, s, color, rng):
    trim = _c(color, (0.55, 0.3, 0.22))
    _block(m, x, y, 11 * s, 9 * s, 4.2 * s, (0.92, 0.86, 0.74), trim, rng,
           floors=1, roof="gable", roof_color=trim)
    m.box(x + 3.2 * s, y + 1.2 * s, 6.4 * s, 0.8 * s, 0.8 * s, 2.6 * s,
          (0.6, 0.38, 0.3))
    m.box(x + 8.6 * s, y, 1.9 * s, 5.2 * s, 7.6 * s, 3.8 * s,
          (0.88, 0.82, 0.7))
    _roof(m, x + 8.6 * s, y, 5.2 * s, 7.6 * s, 3.8 * s, 1.7 * s, trim)
    m.box(x + 8.6 * s, y - 3.88 * s, 1.55 * s, 4.2 * s, 0.12, 3.1 * s,
          (0.78, 0.78, 0.76))
    _car(m, x + 8.6 * s, y - 8.5 * s, math.pi / 2, (0.7, 0.16, 0.14), rng)
    _tree(m, x - 8.5 * s, y + 3 * s, 1.0 * s, rng, clusters=34)
    _tree(m, x - 7.5 * s, y - 5 * s, 0.65 * s, rng, clusters=24)
    for i in range(7):
        _bush(m, x - 5 * s + i * 1.7 * s, y - 5.6 * s, 0.65, rng)
    return ["house with tiled roof, garage, car, garden and trees"]


def _obj_temple(m, x, y, s, color, rng):
    stone = _c(color, (0.88, 0.76, 0.58))
    trim = (0.72, 0.42, 0.2)
    m.box(x, y, 0.7 * s, 22 * s, 22 * s, 1.4 * s, _shade(stone, 0.88))
    m.box(x, y + 2 * s, 3.2 * s, 15 * s, 15 * s, 5.0 * s, stone)
    # Stepped shikhara.
    for i in range(8):
        w = (12.5 - i * 1.25) * s
        m.box(x, y + 3.5 * s, (6.2 + i * 1.55) * s, w, w * 0.92,
              1.6 * s, _jit(rng, stone, 0.05))
        for sx in (-1, 1):
            m.sphere(x + sx * w * 0.52, y + 3.5 * s - w * 0.46,
                     (6.2 + i * 1.55) * s, 0.42 * s, 0.42 * s, 0.55 * s,
                     trim, seg=9, rings=6)
    m.cone(x, y + 3.5 * s, 18.6 * s, 1.5 * s, 3.2 * s, (0.85, 0.62, 0.2),
           seg=14)
    _beam(m, (x, y + 3.5 * s, 21.5 * s), (x, y + 3.5 * s, 24.5 * s), 0.09,
          (0.85, 0.62, 0.2), seg=7)
    _quad(m, [(x, y + 3.5 * s, 24.5 * s), (x + 3.2 * s, y + 3.5 * s, 24.0 * s),
              (x + 3.2 * s, y + 3.5 * s, 22.9 * s),
              (x, y + 3.5 * s, 23.2 * s)], (0.92, 0.5, 0.14), double=True)
    # Pillared hall in front, door, bells, steps, lamps.
    for i in range(5):
        dx = -7.2 + i * 3.6
        m.cylinder(x + dx * s, y - 8.6 * s, 1.4 * s, 0.42 * s, 4.6 * s,
                   stone, seg=12)
        m.box(x + dx * s, y - 8.6 * s, 6.25 * s, 1.15 * s, 1.15 * s,
              0.5 * s, trim)
    m.box(x, y - 8.6 * s, 6.85 * s, 17.5 * s, 3.4 * s, 0.7 * s, trim)
    m.box(x, y - 5.6 * s, 3.1 * s, 3.4 * s, 0.18, 4.6 * s, (0.35, 0.2, 0.12))
    for dx in (-2.6, 2.6):
        m.sphere(x + dx * s, y - 8.6 * s, 5.4 * s, 0.42 * s, 0.42 * s,
                 0.55 * s, (0.85, 0.65, 0.25), seg=11, rings=8)
    for i in range(4):
        m.box(x, y - (11.2 + i * 0.9) * s, 0.55 * s - i * 0.1, 8 * s,
              0.9 * s, 0.55 * s, _shade(stone, 0.92))
    for dx in (-10, 10):
        _lamp(m, x + dx * s, y - 10 * s, 4.8, rng, arm_dir=-1)
        _tree(m, x + dx * s, y + 7 * s, 0.9 * s, rng, clusters=30)
    return ["temple shikhara, pillared hall, bells, flag and steps"]


def _obj_church(m, x, y, s, color, rng):
    wall = _c(color, (0.9, 0.87, 0.8))
    roof_c = (0.4, 0.32, 0.3)
    _block(m, x, y + 3 * s, 15 * s, 26 * s, 10 * s, wall, roof_c, rng,
           floors=2, roof="gable", roof_color=roof_c)
    _block(m, x, y - 11 * s, 8 * s, 8 * s, 20 * s, wall, roof_c, rng,
           floors=5)
    m.cone(x, y - 11 * s, 20.4 * s, 5.4 * s, 9 * s, roof_c, seg=4,
           rot=math.pi / 4)
    m.box(x, y - 11 * s, 30.8 * s, 0.28 * s, 0.28 * s, 3.4 * s,
          (0.85, 0.68, 0.3))
    m.box(x, y - 11 * s, 31.3 * s, 1.9 * s, 0.28 * s, 0.28 * s,
          (0.85, 0.68, 0.3))
    for i in range(4):
        for sx in (-1, 1):
            m.box(x + sx * 7.62 * s, y - 4 * s + i * 5.4 * s, 5.6 * s,
                  0.14, 1.7 * s, 4.6 * s,
                  rng.choice([(0.35, 0.55, 0.85), (0.85, 0.45, 0.3),
                              (0.9, 0.75, 0.3)]))
    _trees_around(m, x, y, 20 * s, 34 * s, rng, n=6)
    return ["church nave, spire tower, cross and stained windows"]


def _obj_mosque(m, x, y, s, color, rng):
    wall = _c(color, (0.93, 0.9, 0.82))
    dome_c = (0.16, 0.5, 0.48)
    _block(m, x, y, 24 * s, 20 * s, 10 * s, wall, dome_c, rng, floors=3)
    m.sphere(x, y, 10.2 * s, 8.5 * s, 8.5 * s, 6.2 * s, dome_c, seg=28,
             rings=16)
    _beam(m, (x, y, 16.2 * s), (x, y, 19.4 * s), 0.11, (0.85, 0.68, 0.3),
          seg=7)
    m.sphere(x + 0.55 * s, y, 19.7 * s, 0.75 * s, 0.18 * s, 0.75 * s,
             (0.85, 0.68, 0.3), seg=14, rings=9)
    for sx in (-1, 1):
        mx = x + sx * 15.5 * s
        m.cylinder(mx, y - 8 * s, 0, 1.5 * s, 24 * s, wall, seg=16,
                   r2=1.15 * s)
        for z in (12, 19):
            m.cylinder(mx, y - 8 * s, z * s, 2.05 * s, 0.55 * s, dome_c,
                       seg=16)
        m.cone(mx, y - 8 * s, 24 * s, 1.9 * s, 4.6 * s, dome_c, seg=16)
    for i in range(5):
        dx = -8 + i * 4
        m.box(x + dx * s, y - 10.12 * s, 3.4 * s, 2.1 * s, 0.16, 5.4 * s,
              (0.2, 0.38, 0.42))
    _trees_around(m, x, y, 34 * s, 24 * s, rng, n=5)
    return ["mosque dome, two minarets, arched doors and courtyard trees"]


def _obj_castle(m, x, y, s, color, rng):
    stone = _c(color, (0.66, 0.62, 0.56))
    roof_c = (0.45, 0.25, 0.2)
    m.box(x, y + 6 * s, 7 * s, 24 * s, 18 * s, 14 * s, stone)
    _roof(m, x, y + 6 * s, 24 * s, 18 * s, 14 * s, 6 * s, roof_c)
    _windows(m, x, y + 6 * s, 24 * s, 18 * s, 14 * s, 4, rng, lit=0.45)
    for sx in (-1, 1):
        for sy in (-1, 1):
            tx, ty = x + sx * 17 * s, y + sy * 13 * s
            m.cylinder(tx, ty, 0, 4.2 * s, 19 * s, _shade(stone, 0.94),
                       seg=18, r2=3.7 * s)
            m.cone(tx, ty, 19 * s, 5.0 * s, 7 * s, roof_c, seg=18)
            _beam(m, (tx, ty, 25.6 * s), (tx, ty, 28.4 * s), 0.08,
                  (0.4, 0.3, 0.2), seg=6)
            _quad(m, [(tx, ty, 28.4 * s), (tx + 2.8 * s, ty, 28.0 * s),
                      (tx + 2.8 * s, ty, 27.0 * s), (tx, ty, 27.2 * s)],
                  (0.75, 0.18, 0.16), double=True)
    for sy, yy in ((-1, y - 13 * s), (1, y + 13 * s)):
        m.box(x, yy, 6 * s, 34 * s, 2.4 * s, 12 * s, _shade(stone, 0.9))
        for i in range(12):
            m.box(x - 16 * s + i * 2.9 * s, yy, 12.7 * s, 1.5 * s,
                  2.6 * s, 1.4 * s, stone)
    for sx in (-1, 1):
        m.box(x + sx * 17 * s, y, 6 * s, 2.4 * s, 26 * s, 12 * s,
              _shade(stone, 0.9))
    m.box(x, y - 13.4 * s, 3.6 * s, 6.5 * s, 0.5 * s, 7.2 * s,
          (0.32, 0.2, 0.12))
    for i in range(5):
        m.box(x - 2.4 * s + i * 1.2 * s, y - 13.72 * s, 3.6 * s, 0.18,
              0.1, 7.0 * s, (0.55, 0.45, 0.32))
    _tree(m, x - 24 * s, y - 16 * s, 1.0 * s, rng, clusters=32)
    _tree(m, x + 24 * s, y - 16 * s, 0.9 * s, rng, clusters=30)
    return ["castle keep, four towers, walls, gate and flags"]


def _obj_tower(m, x, y, s, color, rng):
    wall = _c(color, (0.78, 0.74, 0.68))
    m.cylinder(x, y, 0, 5.2 * s, 34 * s, wall, seg=24, r2=3.4 * s)
    for i in range(9):
        z = (3.5 + i * 3.6) * s
        r = (5.0 - i * 0.18) * s
        for k in range(8):
            a = 2 * math.pi * k / 8 + i * 0.2
            m.box(x + r * math.cos(a), y + r * math.sin(a), z, 0.9 * s,
                  0.9 * s, 1.5 * s, _glass(rng, 0.4), rot=-a)
    m.cylinder(x, y, 34 * s, 4.6 * s, 1.0 * s, (0.4, 0.34, 0.3), seg=24)
    m.cone(x, y, 35 * s, 4.2 * s, 7 * s, (0.55, 0.3, 0.22), seg=24)
    m.sphere(x, y - 4.4 * s, 30 * s, 1.15 * s, 0.25 * s, 1.15 * s,
             (0.95, 0.92, 0.82), seg=18, rings=12)
    _trees_around(m, x, y, 14 * s, 14 * s, rng, n=5)
    return ["tall tower, lit windows, clock face and pointed roof"]


def _wheels(m, x, y, dxs, dy, r, z=None):
    for dx in dxs:
        for sy in (-1, 1):
            _beam(m, (x + dx, y + sy * (dy - 0.16), z or r),
                  (x + dx, y + sy * (dy + 0.16), z or r), r,
                  (0.06, 0.06, 0.07), seg=14)
            _beam(m, (x + dx, y + sy * (dy - 0.18), z or r),
                  (x + dx, y + sy * (dy + 0.18), z or r), r * 0.45,
                  (0.65, 0.67, 0.7), seg=10)


def _obj_car(m, x, y, s, color, rng):
    _car(m, x, y, 0, _c(color, (0.65, 0.15, 0.12)), rng)
    return ["car with glass cabin, wheels, lights and mirrors"]


def _bus(m, x, y, s, color, rng):
    body = _c(color, (0.2, 0.45, 0.68))
    m.box(x, y, 1.75 * s, 10.5 * s, 2.55 * s, 2.9 * s, body)
    m.box(x, y, 3.32 * s, 10.2 * s, 2.4 * s, 0.28 * s, _shade(body, 1.12))
    for i in range(7):
        for sy in (-1, 1):
            m.box(x - 4.2 * s + i * 1.35 * s, y + sy * 1.31 * s, 2.35 * s,
                  1.05 * s, 0.08, 1.05 * s, _glass(rng, 0.35))
    m.box(x + 5.28 * s, y, 2.25 * s, 0.1, 2.15 * s, 1.45 * s,
          (0.14, 0.24, 0.32))
    for sy in (-0.8, 0.8):
        m.box(x + 5.3 * s, y + sy * s, 1.05 * s, 0.08, 0.42 * s, 0.3 * s,
              (1.0, 0.9, 0.6))
    m.box(x - 1.5 * s, y - 1.34 * s, 1.35 * s, 1.15 * s, 0.07, 2.15 * s,
          _shade(body, 0.82))
    _wheels(m, x, y, (-3.6 * s, 3.6 * s), 1.28 * s, 0.55 * s)
    return ["bus with window row, door, lights and wheels"]


def _truck(m, x, y, s, color, rng):
    body = _c(color, (0.2, 0.42, 0.62))
    m.box(x - 1.8 * s, y, 2.15 * s, 6.8 * s, 2.55 * s, 3.3 * s,
          (0.92, 0.92, 0.9))
    m.box(x - 1.8 * s, y - 1.32 * s, 2.5 * s, 5.6 * s, 0.08, 1.5 * s, body)
    m.box(x + 3.6 * s, y, 1.45 * s, 2.7 * s, 2.45 * s, 2.3 * s, body)
    m.box(x + 4.35 * s, y, 2.15 * s, 1.15 * s, 2.2 * s, 1.05 * s,
          (0.14, 0.24, 0.32))
    m.box(x + 5.0 * s, y, 0.95 * s, 0.25 * s, 2.3 * s, 0.55 * s,
          (0.55, 0.57, 0.6))
    _wheels(m, x, y, (-3.8 * s, -1.7 * s, 3.7 * s), 1.28 * s, 0.58 * s)
    return ["truck with cargo box, cab, glass and wheels"]


def _train(m, x, y, s, color, rng):
    body = _c(color, (0.62, 0.2, 0.18))
    for sy in (-0.85, 0.85):
        _beam(m, (x - 24 * s, y + sy * s, 0.28), (x + 24 * s, y + sy * s, 0.28),
              0.09, (0.62, 0.64, 0.66), seg=7)
    for i in range(25):
        m.box(x - 23 * s + i * 1.92 * s, y, 0.12, 0.55 * s, 2.7 * s, 0.16,
              (0.42, 0.32, 0.22))
    # Locomotive.
    m.box(x + 15 * s, y, 2.15 * s, 11 * s, 3.0 * s, 3.4 * s, body)
    m.box(x + 19.2 * s, y, 2.75 * s, 2.4 * s, 2.8 * s, 1.7 * s,
          (0.14, 0.24, 0.32))
    m.box(x + 15 * s, y, 4.05 * s, 10.4 * s, 2.8 * s, 0.35 * s,
          _shade(body, 0.8))
    m.cylinder(x + 12 * s, y, 4.2 * s, 0.45 * s, 1.1 * s, (0.2, 0.2, 0.22),
               seg=12)
    for sy in (-0.9, 0.9):
        m.sphere(x + 20.65 * s, y + sy * s, 1.7 * s, 0.22 * s, 0.22 * s,
                 0.22 * s, (1.0, 0.9, 0.6), seg=10, rings=7)
    _wheels(m, x + 15 * s, y, (-3.8 * s, 0, 3.8 * s), 1.45 * s, 0.62 * s,
            z=0.62 * s)
    for c in range(3):
        cx = x + (2.5 - c * 11.5) * s
        coach = _jit(rng, body, 0.08) if c % 2 == 0 else (0.85, 0.82, 0.76)
        m.box(cx, y, 2.1 * s, 10.6 * s, 2.95 * s, 3.3 * s, coach)
        m.box(cx, y, 3.92 * s, 10.2 * s, 2.75 * s, 0.32 * s,
              _shade(coach, 0.82))
        for i in range(7):
            for sy in (-1, 1):
                m.box(cx - 4.2 * s + i * 1.4 * s, y + sy * 1.52 * s,
                      2.65 * s, 1.0 * s, 0.08, 1.05 * s, _glass(rng, 0.45))
        _wheels(m, cx, y, (-3.7 * s, 3.7 * s), 1.45 * s, 0.58 * s,
                z=0.58 * s)
    return ["locomotive, three coaches, tracks and sleepers"]


def _boat(m, x, y, s, color, rng):
    hull = _c(color, (0.55, 0.3, 0.18))
    _ellipse(m, x, y, 10 * s, 5.2 * s, 0.02, (0.22, 0.5, 0.68))
    pts = [(x - 6.5 * s, y - 1.8 * s, 0.5 * s), (x + 4.8 * s, y - 1.9 * s, 0.5 * s),
           (x + 7.2 * s, y, 1.15 * s), (x + 4.8 * s, y + 1.9 * s, 0.5 * s),
           (x - 6.5 * s, y + 1.8 * s, 0.5 * s), (x - 6.5 * s, y - 1.35 * s, 1.75 * s),
           (x + 4.4 * s, y - 1.45 * s, 1.75 * s), (x + 6.6 * s, y, 1.95 * s),
           (x + 4.4 * s, y + 1.45 * s, 1.75 * s), (x - 6.5 * s, y + 1.35 * s, 1.75 * s)]
    faces = [(0, 1, 6), (0, 6, 5), (1, 2, 7), (1, 7, 6), (2, 3, 8),
             (2, 8, 7), (3, 4, 9), (3, 9, 8), (4, 0, 5), (4, 5, 9),
             (5, 6, 7), (5, 7, 8), (5, 8, 9)]
    m.add(pts, faces, hull, flat=True)
    m.box(x - 2.8 * s, y, 2.45 * s, 3.6 * s, 2.3 * s, 1.5 * s,
          (0.92, 0.88, 0.8))
    _roof(m, x - 2.8 * s, y, 3.6 * s, 2.3 * s, 3.2 * s, 0.9 * s, hull)
    _beam(m, (x + 1.6 * s, y, 1.7 * s), (x + 1.6 * s, y, 10.5 * s), 0.13 * s,
          (0.45, 0.32, 0.2), seg=8)
    _quad(m, [(x + 1.75 * s, y, 10.2 * s), (x + 1.75 * s, y, 3.2 * s),
              (x + 6.0 * s, y, 3.4 * s)], (0.96, 0.94, 0.88), double=True)
    _quad(m, [(x + 1.45 * s, y, 9.6 * s), (x - 2.8 * s, y, 3.8 * s),
              (x + 1.45 * s, y, 3.6 * s)], (0.9, 0.55, 0.3), double=True)
    _person(m, x - 5.2 * s, y, rng)
    return ["boat hull, cabin, mast, sails and water"]


def _helicopter(m, x, y, s, color, rng):
    body = _c(color, (0.72, 0.22, 0.18))
    m.sphere(x, y, 3.4 * s, 3.6 * s, 1.75 * s, 1.65 * s, body, seg=24,
             rings=16)
    m.sphere(x + 2.35 * s, y, 3.75 * s, 1.65 * s, 1.45 * s, 1.25 * s,
             (0.14, 0.28, 0.38), seg=22, rings=14)
    for sy in (-1, 1):
        for i in range(3):
            m.box(x - 0.8 * s + i * 1.35 * s, y + sy * 1.72 * s, 3.85 * s,
                  0.95 * s, 0.08, 0.95 * s, _glass(rng, 0.3))
    _beam(m, (x - 3.2 * s, y, 3.8 * s), (x - 10.5 * s, y, 4.7 * s),
          0.55 * s, body, seg=12, r2=0.28 * s)
    m.box(x - 10.7 * s, y, 5.7 * s, 1.1 * s, 0.18, 2.6 * s, body)
    m.box(x - 10.7 * s, y, 4.55 * s, 1.5 * s, 3.4 * s, 0.16, body)
    for a in (0.25, math.pi / 2 + 0.25):
        dx, dy = math.cos(a), math.sin(a)
        _beam(m, (x - 8.8 * s * dx, y - 8.8 * s * dy, 5.85 * s),
              (x + 8.8 * s * dx, y + 8.8 * s * dy, 5.85 * s), 0.16 * s,
              (0.16, 0.17, 0.19), seg=7)
    _beam(m, (x - 10.7 * s, y - 0.25 * s, 6.15 * s),
          (x - 10.7 * s, y + 0.25 * s, 6.15 * s), 0.32 * s,
          (0.16, 0.17, 0.19), seg=10)
    for sy in (-1, 1):
        _beam(m, (x - 2.8 * s, y + sy * 1.55 * s, 0.45 * s),
              (x + 3.2 * s, y + sy * 1.55 * s, 0.45 * s), 0.13 * s,
              (0.3, 0.32, 0.35), seg=8)
        for dx in (-2.0, 2.2):
            _beam(m, (x + dx * s, y + sy * 1.55 * s, 0.5 * s),
                  (x + dx * s, y + sy * 1.15 * s, 2.1 * s), 0.1 * s,
                  (0.3, 0.32, 0.35), seg=7)
    return ["helicopter body, cockpit, main and tail rotors, skids"]


def _airplane(m, x, y, s, color, rng):
    body = _c(color, (0.9, 0.91, 0.93))
    accent = (0.18, 0.42, 0.68)
    _beam(m, (x - 13 * s, y, 4.2 * s), (x + 12 * s, y, 4.2 * s), 1.85 * s,
          body, seg=24, r2=1.55 * s)
    m.sphere(x + 12.4 * s, y, 4.2 * s, 2.4 * s, 1.55 * s, 1.55 * s, body,
             seg=22, rings=15)
    m.box(x + 13.2 * s, y, 4.95 * s, 1.7 * s, 2.15 * s, 0.85 * s,
          (0.12, 0.24, 0.34))
    for i in range(15):
        for sy in (-1, 1):
            m.box(x - 10.5 * s + i * 1.45 * s, y + sy * 1.84 * s, 4.75 * s,
                  0.72 * s, 0.07, 0.62 * s, _glass(rng, 0.35))
    for sy in (-1, 1):
        _quad(m, [(x + 2.8 * s, y + sy * 1.2 * s, 3.7 * s),
                  (x - 3.4 * s, y + sy * 1.2 * s, 3.7 * s),
                  (x - 5.6 * s, y + sy * 14.5 * s, 4.8 * s),
                  (x - 1.2 * s, y + sy * 14.5 * s, 4.8 * s)],
              accent, double=True)
        _beam(m, (x - 0.4 * s, y + sy * 6.4 * s, 3.15 * s),
              (x + 2.6 * s, y + sy * 6.4 * s, 3.15 * s), 0.95 * s,
              (0.55, 0.58, 0.62), seg=18, r2=0.8 * s)
        _quad(m, [(x - 11.8 * s, y + sy * 0.7 * s, 4.6 * s),
                  (x - 14.2 * s, y + sy * 0.7 * s, 4.6 * s),
                  (x - 14.8 * s, y + sy * 5.2 * s, 5.3 * s),
                  (x - 12.4 * s, y + sy * 5.2 * s, 5.3 * s)],
              accent, double=True)
    _quad(m, [(x - 11.4 * s, y, 5.2 * s), (x - 14.4 * s, y, 5.2 * s),
              (x - 15.2 * s, y, 10.2 * s), (x - 12.6 * s, y, 10.2 * s)],
          accent, double=True)
    for dx, dy in ((8, 0), (-0.5, -2.2), (-0.5, 2.2)):
        _beam(m, (x + dx * s, y + dy * s, 2.7 * s),
              (x + dx * s, y + dy * s, 0.75 * s), 0.16 * s,
              (0.35, 0.37, 0.4), seg=8)
        _beam(m, (x + dx * s, y + dy * s - 0.28 * s, 0.65 * s),
              (x + dx * s, y + dy * s + 0.28 * s, 0.65 * s), 0.62 * s,
              (0.07, 0.07, 0.08), seg=14)
    return ["airplane fuselage, wings, engines, tail and landing gear"]


def _rocket(m, x, y, s, color, rng):
    body = _c(color, (0.92, 0.92, 0.94))
    accent = (0.75, 0.2, 0.16)
    m.cylinder(x, y, 2.2 * s, 2.15 * s, 13.5 * s, body, seg=28)
    m.cone(x, y, 15.7 * s, 2.15 * s, 5.2 * s, accent, seg=28)
    for z in (5.2, 10.8):
        m.cylinder(x, y, z * s, 2.22 * s, 0.65 * s, accent, seg=28)
    for i in range(4):
        a = i * math.pi / 2 + 0.4
        m.sphere(x + 2.08 * s * math.cos(a), y + 2.08 * s * math.sin(a),
                 12.8 * s, 0.48 * s, 0.48 * s, 0.62 * s,
                 (0.2, 0.5, 0.72), seg=13, rings=9)
    for i in range(4):
        a = i * math.pi / 2
        dx, dy = math.cos(a), math.sin(a)
        _quad(m, [(x + 1.7 * s * dx, y + 1.7 * s * dy, 6.6 * s),
                  (x + 4.7 * s * dx, y + 4.7 * s * dy, 1.7 * s),
                  (x + 1.9 * s * dx, y + 1.9 * s * dy, 1.7 * s)],
              accent, double=True)
    m.cylinder(x, y, 0.7 * s, 1.15 * s, 1.7 * s, (0.3, 0.32, 0.35),
               seg=20, r2=1.65 * s)
    m.cone(x, y, -2.9 * s, 1.25 * s, 3.6 * s, (1.0, 0.55, 0.16), seg=20)
    # Flip flame cone downward by a second inner cone look.
    m.sphere(x, y, 0.35 * s, 1.0 * s, 1.0 * s, 1.7 * s, (1.0, 0.78, 0.3),
             seg=16, rings=11)
    for dx in (-4.6, 4.6):
        _beam(m, (x + dx * s, y, 0), (x + dx * s, y, 15 * s), 0.22 * s,
              (0.45, 0.48, 0.52), seg=8)
        for z in (4, 8, 12):
            _beam(m, (x + dx * s, y, z * s), (x, y, z * s), 0.12 * s,
                  (0.45, 0.48, 0.52), seg=7)
    return ["rocket body, nose cone, windows, fins, flame and launch tower"]


def _robot(m, x, y, s, color, rng):
    body = _c(color, (0.62, 0.68, 0.74))
    accent = (0.16, 0.62, 0.66)
    for sx in (-1, 1):
        _beam(m, (x + sx * 1.15 * s, y, 0.7 * s),
              (x + sx * 1.3 * s, y, 3.6 * s), 0.62 * s, body, seg=14)
        m.box(x + sx * 1.15 * s, y - 0.55 * s, 0.35 * s, 1.55 * s,
              2.7 * s, 0.7 * s, _shade(body, 0.72))
        m.sphere(x + sx * 1.3 * s, y, 3.8 * s, 0.78 * s, 0.78 * s,
                 0.78 * s, accent, seg=15, rings=10)
    m.box(x, y, 6.15 * s, 4.7 * s, 2.9 * s, 4.5 * s, body)
    m.box(x, y - 1.52 * s, 6.7 * s, 3.3 * s, 0.12, 2.5 * s,
          (0.1, 0.2, 0.28))
    for i, c in enumerate([(0.2, 0.9, 0.65), (1.0, 0.78, 0.3),
                           (0.9, 0.35, 0.3)]):
        m.sphere(x - 1.05 * s + i * 1.05 * s, y - 1.62 * s, 7.25 * s,
                 0.3 * s, 0.14 * s, 0.3 * s, c, seg=12, rings=8)
    m.box(x, y - 1.62 * s, 5.75 * s, 2.2 * s, 0.08, 0.28 * s, accent)
    for sx in (-1, 1):
        m.sphere(x + sx * 2.75 * s, y, 7.9 * s, 0.95 * s, 0.95 * s,
                 0.95 * s, accent, seg=16, rings=11)
        _beam(m, (x + sx * 2.9 * s, y, 7.7 * s),
              (x + sx * 4.25 * s, y - 0.4 * s, 5.3 * s), 0.55 * s, body,
              seg=13)
        _beam(m, (x + sx * 4.25 * s, y - 0.4 * s, 5.3 * s),
              (x + sx * 4.7 * s, y - 1.0 * s, 3.4 * s), 0.45 * s, body,
              seg=13)
        for f in range(3):
            _beam(m, (x + sx * 4.7 * s, y - 1.0 * s, 3.35 * s),
                  (x + sx * (4.35 + f * 0.35) * s, y - 1.55 * s, 2.45 * s),
                  0.14 * s, _shade(body, 0.75), seg=7)
    m.cylinder(x, y, 8.45 * s, 0.75 * s, 0.65 * s, _shade(body, 0.8),
               seg=14)
    m.box(x, y, 10.65 * s, 3.7 * s, 3.1 * s, 3.15 * s, body)
    m.box(x, y - 1.6 * s, 10.85 * s, 3.05 * s, 0.12, 2.15 * s,
          (0.08, 0.16, 0.24))
    for sx in (-1, 1):
        m.sphere(x + sx * 0.82 * s, y - 1.72 * s, 11.25 * s, 0.38 * s,
                 0.16 * s, 0.38 * s, (0.25, 0.95, 0.85), seg=14, rings=9)
        m.cylinder(x + sx * 2.0 * s, y, 10.35 * s, 0.52 * s, 0.65 * s,
                   accent, seg=14)
    m.box(x, y - 1.72 * s, 10.05 * s, 1.55 * s, 0.08, 0.22 * s, accent)
    _beam(m, (x, y, 12.25 * s), (x, y, 14.0 * s), 0.11 * s, body, seg=7)
    m.sphere(x, y, 14.35 * s, 0.42 * s, 0.42 * s, 0.42 * s,
             (1.0, 0.45, 0.3), seg=14, rings=10)
    return ["robot head, glowing eyes, chest lights, arms, legs and antenna"]


def _obj_bridge(m, x, y, s, color, rng):
    deck_c = _c(color, (0.55, 0.58, 0.62))
    m.box(x, y, 0.04, 64 * s, 18 * s, 0.08, (0.22, 0.5, 0.68))
    for i in range(17):
        t = i / 16
        bx = x - 30 * s + t * 60 * s
        z = (6.5 + 5.5 * math.sin(math.pi * t)) * s
        m.box(bx, y, z, 4.1 * s, 9.5 * s, 0.85 * s, deck_c)
        m.box(bx, y, z + 0.48 * s, 4.1 * s, 7.4 * s, 0.12, (0.16, 0.17, 0.19))
        for sy in (-1, 1):
            m.box(bx, y + sy * 4.55 * s, z + 1.05 * s, 4.1 * s, 0.22,
                  1.15 * s, _shade(deck_c, 0.82))
    for dx in (-24, -12, 0, 12, 24):
        z = (6.5 + 5.5 * math.sin(math.pi * (dx + 30) / 60)) * s
        for sy in (-1, 1):
            m.cylinder(x + dx * s, y + sy * 3.4 * s, 0, 1.05 * s, z,
                       (0.66, 0.64, 0.6), seg=14)
        m.box(x + dx * s, y, z - 0.75 * s, 2.4 * s, 9.2 * s, 0.8 * s,
              (0.6, 0.58, 0.54))
    for dx in (-18, 18):
        tx = x + dx * s
        for sy in (-1, 1):
            _beam(m, (tx, y + sy * 4.4 * s, 0), (tx, y + sy * 4.4 * s, 24 * s),
                  0.55 * s, deck_c, seg=12)
        m.box(tx, y, 23.4 * s, 1.1 * s, 9.6 * s, 1.1 * s, deck_c)
        for k in range(-4, 5):
            if k == 0:
                continue
            bx = tx + k * 4.6 * s
            z = (7.4 + 5.5 * math.sin(math.pi * (bx - x + 30 * s) / (60 * s))) * s
            for sy in (-1, 1):
                _beam(m, (tx, y + sy * 4.4 * s, 23.2 * s),
                      (bx, y + sy * 4.4 * s, z), 0.09, (0.85, 0.87, 0.9),
                      seg=6)
    _car(m, x - 8 * s, y - 1.9 * s, 0, (0.85, 0.85, 0.87), rng)
    # Lift the car visually is not possible after placement; road strip
    # at deck height is already shown, car sits on the approach.
    for dx in (-27, 27):
        _tree(m, x + dx * s, y - 10 * s, 0.9 * s, rng, clusters=28)
        _tree(m, x + dx * s, y + 10 * s, 0.9 * s, rng, clusters=28)
    return ["arched bridge deck, pillars, towers, cables, rails and river"]


def _obj_station(m, x, y, s, color, rng):
    trim = _c(color, (0.62, 0.3, 0.2))
    _block(m, x, y + 11 * s, 34 * s, 13 * s, 11 * s, (0.88, 0.8, 0.68),
           trim, rng, floors=3, roof="gable", sign=trim, roof_color=trim)
    m.box(x, y - 2 * s, 0.65 * s, 50 * s, 8 * s, 1.3 * s, (0.68, 0.68, 0.66))
    for dx in (-22, -11, 0, 11, 22):
        m.cylinder(x + dx * s, y - 1 * s, 1.3 * s, 0.28 * s, 6.2 * s,
                   (0.4, 0.44, 0.48), seg=10)
    _quad(m, [(x - 26 * s, y - 6.5 * s, 7.2 * s),
              (x + 26 * s, y - 6.5 * s, 7.2 * s),
              (x + 26 * s, y + 3.5 * s, 8.6 * s),
              (x - 26 * s, y + 3.5 * s, 8.6 * s)], trim, double=True)
    _train(m, x, y - 11.5 * s, 0.92 * s, color, rng)
    for dx in (-16, 16):
        _lamp(m, x + dx * s, y - 4.5 * s, 5.4, rng, arm_dir=-1)
        _person(m, x + dx * 0.6 * s, y - 2.5 * s, rng)
    return ["station building, platform, canopy, train and tracks"]


def _obj_airport(m, x, y, s, color, rng):
    trim = _c(color, (0.18, 0.42, 0.62))
    _block(m, x - 8 * s, y + 10 * s, 42 * s, 18 * s, 13 * s,
           (0.78, 0.82, 0.86), trim, rng, floors=4, sign=trim)
    for i in range(9):
        m.box(x - 26 * s + i * 4.5 * s, y + 0.85 * s, 3.4 * s, 3.7 * s,
              0.14, 6.2 * s, _glass(rng, 0.5))
    tx = x + 24 * s
    m.cylinder(tx, y + 10 * s, 0, 2.6 * s, 25 * s, (0.82, 0.84, 0.86),
               seg=18, r2=2.0 * s)
    m.cylinder(tx, y + 10 * s, 25 * s, 4.4 * s, 3.6 * s, (0.14, 0.3, 0.42),
               seg=18, r2=3.8 * s)
    m.cone(tx, y + 10 * s, 28.6 * s, 4.0 * s, 2.4 * s, trim, seg=18)
    m.box(x, y - 15 * s, 0.05, 72 * s, 13 * s, 0.1, (0.16, 0.17, 0.19))
    for i in range(12):
        m.box(x - 33 * s + i * 6 * s, y - 15 * s, 0.13, 3.2 * s, 0.35,
              0.04, (0.94, 0.94, 0.9))
    _airplane(m, x - 4 * s, y - 15 * s, 0.82 * s, None, rng)
    return ["airport terminal, control tower, runway and airplane"]


def _obj_stadium(m, x, y, s, color, rng):
    trim = _c(color, (0.2, 0.45, 0.68))
    _ellipse(m, x, y, 27 * s, 18 * s, 0.12, (0.28, 0.58, 0.3))
    _ellipse(m, x, y, 21 * s, 13.5 * s, 0.2, (0.34, 0.64, 0.34))
    for tier in range(5):
        rx, ry = (29 + tier * 2.2) * s, (20 + tier * 1.7) * s
        z = (2.2 + tier * 2.0) * s
        seg = 44
        for i in range(seg):
            a = 2 * math.pi * i / seg
            bx, by = x + rx * math.cos(a), y + ry * math.sin(a)
            m.box(bx, by, z, 4.6 * s, 2.3 * s, 1.9 * s,
                  _jit(rng, trim if tier % 2 else (0.85, 0.86, 0.88), 0.07),
                  rot=-a + math.pi / 2)
    for dx, dy in ((-31, -21), (31, -21), (-31, 21), (31, 21)):
        _beam(m, (x + dx * s, y + dy * s, 0),
              (x + dx * s, y + dy * s, 19 * s), 0.32 * s,
              (0.45, 0.48, 0.52), seg=9)
        m.box(x + dx * s, y + dy * s, 19.8 * s, 5.2 * s, 0.5 * s, 2.4 * s,
              (0.25, 0.28, 0.32))
        for k in range(4):
            m.sphere(x + (dx - 1.8 + k * 1.2) * s, y + dy * s, 19.8 * s,
                     0.34 * s, 0.2 * s, 0.34 * s, (1.0, 0.95, 0.78),
                     seg=9, rings=6)
    return ["stadium oval tiers, green field and floodlights"]


def _obj_village(m, x, y, s, color, rng):
    m.box(x, y - 3 * s, 0.04, 62 * s, 6.5 * s, 0.08, (0.56, 0.46, 0.33))
    spots = [(-22, 10, 0.9), (-8, 13, 1.05), (7, 11, 0.95), (21, 12, 0.85),
             (-16, -14, 0.8), (0, -15, 0.9), (16, -14, 0.8)]
    for dx, dy, hs in spots:
        _obj_house(m, x + dx * s, y + dy * s, hs * s, color, rng)
    for dx, dy in ((-27, -6), (-3, 4), (12, 3), (27, -5), (4, 20)):
        _tree(m, x + dx * s, y + dy * s, rng.uniform(0.8, 1.05) * s, rng,
              clusters=30)
    # Well.
    m.cylinder(x - 2 * s, y - 7 * s, 0, 1.7 * s, 1.15 * s, (0.62, 0.58, 0.52),
               seg=18, r2=1.85 * s)
    m.cylinder(x - 2 * s, y - 7 * s, 0.85 * s, 1.45 * s, 0.25 * s,
               (0.22, 0.5, 0.68), seg=18)
    for sx in (-1, 1):
        _beam(m, (x - 2 * s + sx * 1.8 * s, y - 7 * s, 0),
              (x - 2 * s + sx * 1.8 * s, y - 7 * s, 3.4 * s), 0.14 * s,
              (0.45, 0.32, 0.2), seg=7)
    _roof(m, x - 2 * s, y - 7 * s, 4.4 * s, 4.4 * s, 3.4 * s, 1.3 * s,
          (0.62, 0.3, 0.2))
    for dx in (-18, 9, 24):
        _person(m, x + dx * s, y - 4.5 * s, rng)
    return ["village houses, dirt road, well, trees and people"]


def _obj_city(m, x, y, s, color, rng):
    m.box(x, y, 0.04, 76 * s, 11 * s, 0.08, (0.16, 0.17, 0.19))
    for i in range(14):
        m.box(x - 35 * s + i * 5.4 * s, y, 0.12, 2.8 * s, 0.28, 0.04,
              (0.93, 0.9, 0.78))
    heights = [22, 34, 27, 42, 30, 38, 24]
    for i, h in enumerate(heights):
        dx = -33 + i * 11
        for sy, yy in ((-1, y - 15 * s), (1, y + 15 * s)):
            hh = h * (0.82 if sy > 0 else 1.0) * s
            wall = rng.choice([(0.82, 0.79, 0.72), (0.66, 0.72, 0.78),
                               (0.78, 0.62, 0.5), (0.72, 0.74, 0.76)])
            _block(m, x + dx * s, yy, 9.5 * s, 13 * s, hh, wall,
                   _c(color, (0.3, 0.42, 0.5)), rng)
    for i, dx in enumerate((-27, -12, 3, 18, 31)):
        _car(m, x + dx * s, y + (2.7 if i % 2 else -2.7) * s,
             0 if i % 2 else math.pi,
             rng.choice([(0.85, 0.85, 0.87), (0.65, 0.15, 0.12),
                         (0.15, 0.3, 0.6), (0.16, 0.16, 0.18)]), rng)
        _lamp(m, x + dx * s, y - 6.8 * s, 6.2, rng, arm_dir=1)
        _tree(m, x + (dx + 5) * s, y + 6.8 * s, 0.62 * s, rng, clusters=34)
    return ["city towers both sides, road, cars, lamps and trees"]


def _obj_park(m, x, y, s, color, rng, garden=False):
    _patch_grid(m, x, y, 50 * s, 38 * s, 16, 12,
                [(0.27, 0.54, 0.28), (0.33, 0.6, 0.32), (0.23, 0.48, 0.26)],
                rng, z=0.01)
    m.box(x, y, 0.06, 50 * s, 3.4 * s, 0.1, (0.72, 0.66, 0.56))
    m.box(x, y, 0.07, 3.4 * s, 38 * s, 0.1, (0.72, 0.66, 0.56))
    _obj_fountain(m, x, y, 0.85 * s, color, rng)
    for dx, dy in ((-19, 12), (-11, -13), (12, 13), (20, -11), (-21, -4),
                   (21, 5), (-6, 15), (7, -15)):
        _tree(m, x + dx * s, y + dy * s, rng.uniform(0.75, 1.05) * s, rng,
              clusters=32)
    for i in range(12):
        _bush(m, x + rng.uniform(-23, 23) * s, y + rng.uniform(-16, 16) * s,
              rng.uniform(0.6, 0.95), rng)
    for _ in range(90 if garden else 45):
        m.sphere(x + rng.uniform(-24, 24) * s, y + rng.uniform(-17, 17) * s,
                 0.22, 0.16, 0.16, 0.14,
                 rng.choice([(0.9, 0.35, 0.4), (0.95, 0.8, 0.3),
                             (0.95, 0.95, 0.95), (0.75, 0.5, 0.85)]),
                 seg=7, rings=5)
    for dx in (-14, 14):
        m.box(x + dx * s, y - 3.2 * s, 0.62, 3.2 * s, 0.75 * s, 0.14,
              (0.52, 0.36, 0.22))
        m.box(x + dx * s, y - 2.75 * s, 1.15, 3.2 * s, 0.14, 0.85 * s,
              (0.52, 0.36, 0.22))
        _lamp(m, x + dx * s, y + 3.4 * s, 4.6, rng, arm_dir=-1)
    return [("garden flowers, paths, fountain, trees and benches" if garden
             else "park lawn, paths, fountain, trees, benches and lamps")]


def _obj_forest(m, x, y, s, color, rng):
    _patch_grid(m, x, y, 56 * s, 44 * s, 15, 12,
                [(0.2, 0.44, 0.22), (0.26, 0.5, 0.26), (0.17, 0.38, 0.2)],
                rng, z=0.01)
    for _ in range(26):
        _tree(m, x + rng.uniform(-25, 25) * s, y + rng.uniform(-19, 19) * s,
              rng.uniform(0.75, 1.35) * s, rng, clusters=30)
    for _ in range(18):
        _bush(m, x + rng.uniform(-25, 25) * s, y + rng.uniform(-19, 19) * s,
              rng.uniform(0.7, 1.15), rng)
    for _ in range(14):
        r = rng.uniform(0.35, 1.0)
        m.sphere(x + rng.uniform(-25, 25) * s, y + rng.uniform(-19, 19) * s,
                 r * 0.35, r, r * 0.85, r * 0.6, (0.52, 0.5, 0.47),
                 seg=9, rings=6)
    return ["forest of branched trees, bushes and rocks"]


def _obj_mountain(m, x, y, s, color, rng):
    peaks = [(-16, 4, 17, 24), (0, 8, 22, 34), (17, 3, 15, 21),
             (-7, -9, 12, 16), (11, -10, 13, 18)]
    for dx, dy, r, h in peaks:
        m.cone(x + dx * s, y + dy * s, 0, r * s, h * s,
               _c(color, (0.48, 0.47, 0.45)), seg=26)
        m.cone(x + dx * s, y + dy * s, h * 0.68 * s, r * 0.34 * s,
               h * 0.34 * s, (0.95, 0.97, 0.99), seg=26)
        for _ in range(9):
            a = rng.uniform(0, 2 * math.pi)
            rr = rng.uniform(0.45, 0.9) * r
            px, py = x + (dx + rr * math.cos(a)) * s, y + (dy + rr * math.sin(a)) * s
            pz = max(0.4, h * (1 - rr / r) * 0.82) * s
            if pz > h * 0.62 * s:
                continue
            _beam(m, (px, py, pz), (px, py, pz + 1.5 * s), 0.14 * s,
                  (0.36, 0.25, 0.16), seg=6)
            m.cone(px, py, pz + 0.8 * s, 1.05 * s, 3.0 * s,
                   _jit(rng, rng.choice(GREENS[:4]), 0.09), seg=9)
    _ellipse(m, x + 4 * s, y - 19 * s, 15 * s, 6.5 * s, 0.08,
             (0.25, 0.55, 0.72))
    return ["snow mountain peaks, pine slopes and a lake at the base"]


def _obj_lake(m, x, y, s, color, rng):
    _ellipse(m, x, y, 24 * s, 16 * s, 0.03, (0.62, 0.58, 0.46))
    _ellipse(m, x, y, 22 * s, 14.5 * s, 0.1, _c(color, (0.22, 0.52, 0.72)))
    _ellipse(m, x - 5 * s, y + 3 * s, 12 * s, 6 * s, 0.14, (0.38, 0.68, 0.86))
    for i in range(14):
        a = 2 * math.pi * i / 14
        px, py = x + 24.5 * s * math.cos(a), y + 16.5 * s * math.sin(a)
        if i % 2 == 0:
            _tree(m, px, py, rng.uniform(0.7, 0.95) * s, rng, clusters=28)
        else:
            _bush(m, px, py, 0.9, rng)
    _boat(m, x + 3 * s, y - 2 * s, 0.72 * s, None, rng)
    for dx, dy in ((-13, 5), (-8, -7), (12, 7)):
        m.sphere(x + dx * s, y + dy * s, 0.42, 0.85, 0.5, 0.42,
                 (0.95, 0.95, 0.94), seg=11, rings=8)
        m.sphere(x + dx * s + 0.75, y + dy * s, 0.78, 0.32, 0.3, 0.32,
                 (0.95, 0.95, 0.94), seg=10, rings=7)
        m.cone(x + dx * s + 1.25, y + dy * s, 0.68, 0.16, 0.28,
               (0.95, 0.62, 0.2), seg=8)
    return ["lake water, tree banks, boat and ducks"]


def _obj_river(m, x, y, s, color, rng):
    for i in range(15):
        t = i / 14
        bx = x - 33 * s + t * 66 * s
        by = y + math.sin(t * math.pi * 1.6) * 5.5 * s
        m.box(bx, by, 0.06, 5.4 * s, 11 * s, 0.12,
              _c(color, (0.24, 0.54, 0.72)), rot=math.cos(t * 5) * 0.18)
        m.box(bx, by + 6.4 * s, 0.04, 5.4 * s, 2.2 * s, 0.1, (0.62, 0.56, 0.42))
        m.box(bx, by - 6.4 * s, 0.04, 5.4 * s, 2.2 * s, 0.1, (0.62, 0.56, 0.42))
    for dx, dy in ((-27, 11), (-15, -11), (-2, 12), (12, -11), (26, 11)):
        _tree(m, x + dx * s, y + dy * s, rng.uniform(0.8, 1.0) * s, rng,
              clusters=30)
    _boat(m, x - 8 * s, y + 2 * s, 0.62 * s, None, rng)
    return ["curving river, sandy banks, trees and boat"]


def _obj_pool(m, x, y, s, color, rng):
    m.box(x, y, 0.12, 25 * s, 17 * s, 0.24, (0.82, 0.8, 0.74))
    m.box(x, y, 0.3, 20 * s, 12 * s, 0.22, _c(color, (0.2, 0.62, 0.82)))
    for i in range(5):
        m.box(x - 8 * s + i * 4 * s, y, 0.43, 0.22, 11.6 * s, 0.04,
              (0.95, 0.95, 0.95))
    for sx in (-1, 1):
        _beam(m, (x + sx * 10.6 * s, y - 2 * s, 0.2),
              (x + sx * 10.6 * s, y - 2 * s, 2.0 * s), 0.09,
              (0.7, 0.72, 0.75), seg=8)
        _beam(m, (x + sx * 10.6 * s, y + 2 * s, 0.2),
              (x + sx * 10.6 * s, y + 2 * s, 2.0 * s), 0.09,
              (0.7, 0.72, 0.75), seg=8)
    for dx in (-8, 0, 8):
        m.box(x + dx * s, y - 10.2 * s, 0.55, 3.4 * s, 1.25 * s, 0.22,
              (0.9, 0.88, 0.84))
        m.box(x + dx * s - 1.85 * s, y - 10.2 * s, 1.05, 0.9 * s, 1.25 * s,
              1.05 * s, (0.9, 0.88, 0.84))
        _beam(m, (x + dx * s + 2.8 * s, y - 10.2 * s, 0),
              (x + dx * s + 2.8 * s, y - 10.2 * s, 3.6 * s), 0.08,
              (0.6, 0.62, 0.65), seg=7)
        m.cone(x + dx * s + 2.8 * s, y - 10.2 * s, 3.35 * s, 2.35 * s,
               1.15 * s, rng.choice([(0.9, 0.45, 0.25), (0.25, 0.6, 0.7),
                                      (0.95, 0.8, 0.3)]), seg=16)
    _tree(m, x - 15 * s, y + 8 * s, 0.9 * s, rng, clusters=30)
    _tree(m, x + 15 * s, y + 8 * s, 0.9 * s, rng, clusters=30)
    return ["swimming pool, lane lines, ladders, loungers and umbrellas"]


def _obj_field(m, x, y, s, color, rng):
    _patch_grid(m, x, y, 54 * s, 36 * s, 15, 11,
                [(0.4, 0.32, 0.2), (0.46, 0.37, 0.23), (0.36, 0.42, 0.2)],
                rng, z=0.0)
    rows, per = 12, 28
    for row in range(rows):
        yy = y - 16 * s + row * 2.65 * s
        m.box(x, yy, 0.1, 50 * s, 1.25 * s, 0.2, (0.37, 0.28, 0.18))
        for i in range(per):
            px = x - 24 * s + i * 1.45 * s + rng.uniform(-0.15, 0.15)
            ph = rng.uniform(1.15, 1.75) * s
            _beam(m, (px, yy, 0.16), (px, yy, 0.16 + ph), 0.03,
                  (0.24, 0.48, 0.2), seg=5, r2=0.017)
            for lv in range(4):
                _leaf(m, px, yy, 0.35 + ph * lv / 4, 0.72 * s, 0.11,
                      rng.uniform(0, 2 * math.pi), rng.uniform(0.15, 0.5),
                      _jit(rng, rng.choice(GREENS), 0.1))
    m.box(x, y + 20.5 * s, 0.08, 54 * s, 1.7 * s, 0.14, (0.25, 0.52, 0.7))
    _obj_house(m, x - 25 * s, y + 13 * s, 0.62 * s, color, rng)
    for dx in (-18, -6, 7, 19):
        _tree(m, x + dx * s, y - 20 * s, 0.85 * s, rng, clusters=28)
    return ["crop rows with individual plants, irrigation and farm house"]


def _obj_street(m, x, y, s, color, rng):
    return _obj_city(m, x, y, 0.92 * s, color, rng)


def _obj_fountain(m, x, y, s, color, rng):
    stone = _c(color, (0.78, 0.8, 0.82))
    m.cylinder(x, y, 0, 6.4 * s, 1.05 * s, stone, seg=30, r2=6.8 * s)
    m.cylinder(x, y, 0.82 * s, 5.9 * s, 0.28 * s, (0.25, 0.6, 0.82), seg=30)
    m.cylinder(x, y, 0.9 * s, 0.75 * s, 3.4 * s, stone, seg=18)
    m.cylinder(x, y, 4.15 * s, 3.5 * s, 0.65 * s, stone, seg=26, r2=3.8 * s)
    m.cylinder(x, y, 4.65 * s, 3.25 * s, 0.2 * s, (0.3, 0.66, 0.88), seg=26)
    m.cylinder(x, y, 4.7 * s, 0.42 * s, 2.4 * s, stone, seg=14)
    m.cylinder(x, y, 6.95 * s, 1.85 * s, 0.5 * s, stone, seg=22, r2=2.05 * s)
    m.sphere(x, y, 8.15 * s, 0.62 * s, 0.62 * s, 0.78 * s,
             (0.45, 0.75, 0.92), seg=16, rings=11)
    for i in range(16):
        a = 2 * math.pi * i / 16
        _beam(m, (x + 3.3 * s * math.cos(a), y + 3.3 * s * math.sin(a), 4.65 * s),
              (x + 5.55 * s * math.cos(a), y + 5.55 * s * math.sin(a), 1.15 * s),
              0.075 * s, (0.55, 0.82, 0.95), seg=6)
        _beam(m, (x + 1.7 * s * math.cos(a), y + 1.7 * s * math.sin(a), 7.35 * s),
              (x + 3.15 * s * math.cos(a), y + 3.15 * s * math.sin(a), 4.8 * s),
              0.06 * s, (0.55, 0.82, 0.95), seg=6)
    return ["three tier fountain with falling water jets"]


def _floor(m, x, y, w, d, rng):
    for i in range(9):
        m.box(x, y - d / 2 + d * (i + 0.5) / 9, -0.03, w, d / 9 * 0.96, 0.06,
              _jit(rng, (0.6, 0.45, 0.3), 0.07))


def _obj_table(m, x, y, s, color, rng):
    _floor(m, x, y, 8 * s, 7 * s, rng)
    wood = _c(color, (0.52, 0.36, 0.22))
    m.box(x, y, 2.25 * s, 4.6 * s, 2.7 * s, 0.22 * s, wood)
    for sx in (-1, 1):
        for sy in (-1, 1):
            _beam(m, (x + sx * 2.0 * s, y + sy * 1.05 * s, 0),
                  (x + sx * 2.0 * s, y + sy * 1.05 * s, 2.15 * s), 0.14 * s,
                  _shade(wood, 0.85), seg=9)
    m.box(x - 1.1 * s, y, 2.48 * s, 1.25 * s, 0.9 * s, 0.22 * s,
          (0.7, 0.25, 0.2), rot=0.25)
    m.box(x - 1.05 * s, y, 2.68 * s, 1.05 * s, 0.78 * s, 0.18 * s,
          (0.2, 0.38, 0.55), rot=0.1)
    m.cylinder(x + 1.35 * s, y - 0.55 * s, 2.36 * s, 0.34 * s, 0.72 * s,
               (0.85, 0.5, 0.3), seg=15, r2=0.42 * s)
    for lv in range(12):
        _leaf(m, x + 1.35 * s, y - 0.55 * s, 3.35 * s, 0.72 * s, 0.1,
              rng.uniform(0, 2 * math.pi), rng.uniform(0.25, 0.75),
              _jit(rng, rng.choice(GREENS), 0.1))
    m.cylinder(x + 0.55 * s, y + 0.72 * s, 2.36 * s, 0.3 * s, 0.42 * s,
               (0.92, 0.9, 0.86), seg=15)
    return ["wooden table with books, plant and cup on a floor"]


def _obj_sofa(m, x, y, s, color, rng):
    _floor(m, x, y, 9 * s, 7 * s, rng)
    m.box(x, y - 0.4 * s, 0.03, 6.6 * s, 4.4 * s, 0.06, (0.55, 0.35, 0.32))
    fabric = _c(color, (0.3, 0.48, 0.55))
    m.box(x, y, 0.75 * s, 5.4 * s, 2.5 * s, 1.15 * s, fabric)
    for i in range(3):
        m.box(x - 1.72 * s + i * 1.72 * s, y - 0.18 * s, 1.42 * s,
              1.58 * s, 2.05 * s, 0.42 * s, _jit(rng, fabric, 0.05))
        m.box(x - 1.72 * s + i * 1.72 * s, y + 0.92 * s, 2.35 * s,
              1.58 * s, 0.55 * s, 1.75 * s, _jit(rng, fabric, 0.07))
    for sx in (-1, 1):
        m.box(x + sx * 2.85 * s, y, 1.55 * s, 0.75 * s, 2.6 * s, 2.15 * s,
              _shade(fabric, 0.9))
        _beam(m, (x + sx * 2.45 * s, y - 1.0 * s, 0),
              (x + sx * 2.45 * s, y - 1.0 * s, 0.35 * s), 0.11 * s,
              (0.4, 0.28, 0.18), seg=8)
    for dx, c in ((-1.7, (0.9, 0.72, 0.3)), (1.7, (0.85, 0.45, 0.35))):
        m.box(x + dx * s, y + 0.55 * s, 2.05 * s, 1.05 * s, 0.34 * s,
              1.05 * s, c, rot=0.18)
    return ["three seat sofa with cushions, arms, pillows and rug"]


def _obj_bed(m, x, y, s, color, rng):
    _floor(m, x, y, 8 * s, 9 * s, rng)
    wood = (0.48, 0.34, 0.22)
    blanket = _c(color, (0.32, 0.5, 0.68))
    m.box(x, y, 0.85 * s, 4.4 * s, 6.6 * s, 0.75 * s, wood)
    m.box(x, y, 1.42 * s, 4.15 * s, 6.3 * s, 0.55 * s, (0.94, 0.93, 0.9))
    m.box(x, y - 0.95 * s, 1.72 * s, 4.25 * s, 4.35 * s, 0.34 * s, blanket)
    m.box(x, y + 0.95 * s, 1.86 * s, 4.25 * s, 0.7 * s, 0.22 * s,
          _shade(blanket, 1.18))
    m.box(x, y + 3.45 * s, 2.15 * s, 4.5 * s, 0.32 * s, 3.4 * s, wood)
    m.box(x, y - 3.45 * s, 1.35 * s, 4.5 * s, 0.3 * s, 1.9 * s, wood)
    for sx in (-1, 1):
        m.box(x + sx * 1.08 * s, y + 2.45 * s, 1.92 * s, 1.75 * s,
              1.05 * s, 0.38 * s, (0.97, 0.96, 0.94))
        m.box(x + sx * 3.25 * s, y + 2.7 * s, 1.05 * s, 1.25 * s, 1.25 * s,
              2.1 * s, wood)
        _obj_lamp(m, x + sx * 3.25 * s, y + 2.7 * s, 0.62 * s, None, rng,
                  base_z=2.1 * s)
    return ["bed with blanket, pillows, headboard and side lamps"]


def _obj_lamp(m, x, y, s, color, rng, base_z=0.0):
    pole = (0.3, 0.32, 0.35)
    if base_z == 0:
        _lamp(m, x, y, 5.6 * s, rng, arm_dir=-1)
        return ["street lamp with arm and glowing head"]
    m.cylinder(x, y, base_z, 0.42 * s, 0.16 * s, pole, seg=14)
    _beam(m, (x, y, base_z), (x, y, base_z + 1.65 * s), 0.09 * s, pole,
          seg=8)
    m.cylinder(x, y, base_z + 1.55 * s, 0.78 * s, 1.05 * s,
               _c(color, (0.95, 0.8, 0.55)), seg=18, r2=0.55 * s)
    return ["table lamp"]


def _animal(m, kind, x, y, s, color, rng):
    if kind == "elephant":
        body = _c(color, (0.58, 0.6, 0.64))
        m.sphere(x, y, 3.1 * s, 3.5 * s, 2.0 * s, 2.0 * s, body, seg=24,
                 rings=16)
        m.sphere(x + 3.7 * s, y, 3.7 * s, 1.75 * s, 1.65 * s, 1.75 * s, body,
                 seg=22, rings=15)
        for sy in (-1, 1):
            m.sphere(x + 3.15 * s, y + sy * 1.65 * s, 3.9 * s, 1.25 * s,
                     0.28 * s, 1.45 * s, _shade(body, 0.9), seg=18, rings=12)
            m.sphere(x + 4.85 * s, y + sy * 0.72 * s, 4.15 * s, 0.2 * s,
                     0.2 * s, 0.2 * s, (0.08, 0.08, 0.09), seg=10, rings=7)
            _beam(m, (x + 4.9 * s, y + sy * 0.55 * s, 2.9 * s),
                  (x + 6.4 * s, y + sy * 0.75 * s, 2.35 * s), 0.17 * s,
                  (0.94, 0.92, 0.86), seg=9, r2=0.07 * s)
        pts = [(5.25, 3.55), (6.15, 2.9), (6.55, 1.9), (6.35, 0.95)]
        for (x1, z1), (x2, z2) in zip(pts, pts[1:]):
            _beam(m, (x + x1 * s, y, z1 * s), (x + x2 * s, y, z2 * s),
                  0.48 * s, body, seg=13, r2=0.34 * s)
        for dx in (-2.35, 2.2):
            for sy in (-1, 1):
                _beam(m, (x + dx * s, y + sy * 1.25 * s, 0.35 * s),
                      (x + dx * s, y + sy * 1.25 * s, 2.7 * s), 0.68 * s,
                      body, seg=14)
        _beam(m, (x - 3.45 * s, y, 3.7 * s), (x - 4.25 * s, y, 1.7 * s),
              0.18 * s, body, seg=8, r2=0.1 * s)
        m.box(x - 0.3 * s, y, 5.12 * s, 3.4 * s, 2.7 * s, 0.28 * s,
              (0.72, 0.25, 0.3))
        return ["elephant with trunk, ears, tusks, legs and saddle cloth"]
    body = _c(color, {"dog": (0.72, 0.52, 0.32), "horse": (0.5, 0.34, 0.22),
                      "cow": (0.92, 0.9, 0.86)}[kind])
    scale_h = {"dog": 0.62, "horse": 1.25, "cow": 1.05}[kind]
    hs = s * scale_h
    m.sphere(x, y, 2.05 * hs, 2.55 * hs, 1.05 * hs, 1.05 * hs, body, seg=22,
             rings=15)
    neck = (x + 2.55 * hs, y, 2.75 * hs) if kind != "dog" else (x + 2.35 * hs, y, 2.45 * hs)
    _beam(m, (x + 1.9 * hs, y, 2.2 * hs), neck, 0.62 * hs, body, seg=13)
    m.sphere(neck[0] + 0.55 * hs, y, neck[2] + 0.25 * hs, 0.95 * hs,
             0.62 * hs, 0.68 * hs, body, seg=19, rings=13)
    m.box(neck[0] + 1.45 * hs, y, neck[2] + 0.02 * hs, 1.05 * hs, 0.72 * hs,
          0.62 * hs, _shade(body, 0.88))
    for sy in (-1, 1):
        m.sphere(neck[0] + 0.85 * hs, y + sy * 0.58 * hs, neck[2] + 0.48 * hs,
                 0.17 * hs, 0.14 * hs, 0.17 * hs, (0.08, 0.08, 0.09),
                 seg=10, rings=7)
        if kind == "dog":
            m.sphere(neck[0] + 0.25 * hs, y + sy * 0.62 * hs,
                     neck[2] + 0.28 * hs, 0.42 * hs, 0.18 * hs, 0.72 * hs,
                     _shade(body, 0.72), seg=12, rings=8)
        elif kind == "cow":
            _beam(m, (neck[0] + 0.35 * hs, y + sy * 0.45 * hs, neck[2] + 0.82 * hs),
                  (neck[0] + 0.15 * hs, y + sy * 1.05 * hs, neck[2] + 1.25 * hs),
                  0.13 * hs, (0.88, 0.84, 0.74), seg=8, r2=0.06 * hs)
            m.sphere(neck[0] + 0.2 * hs, y + sy * 0.72 * hs, neck[2] + 0.35 * hs,
                     0.48 * hs, 0.18 * hs, 0.34 * hs, (0.9, 0.72, 0.7),
                     seg=11, rings=8)
        else:
            m.cone(neck[0] + 0.25 * hs, y + sy * 0.38 * hs, neck[2] + 0.78 * hs,
                   0.2 * hs, 0.62 * hs, _shade(body, 0.8), seg=9)
    if kind == "horse":
        for i in range(7):
            t = i / 6
            m.box(x + (1.75 + t * 1.05) * hs, y, (3.05 + t * 0.85) * hs,
                  0.42 * hs, 0.2 * hs, 0.95 * hs, (0.22, 0.15, 0.1))
        m.box(x - 0.15 * hs, y, 3.12 * hs, 1.75 * hs, 1.55 * hs, 0.3 * hs,
              (0.62, 0.3, 0.2))
    if kind == "cow":
        for dx, dy in ((-1.1, 0.72), (0.55, -0.78), (1.25, 0.62)):
            m.sphere(x + dx * hs, y + dy * hs, 2.25 * hs, 0.78 * hs,
                     0.34 * hs, 0.72 * hs, (0.42, 0.3, 0.22), seg=13, rings=9)
        m.sphere(x - 0.7 * hs, y, 1.12 * hs, 0.72 * hs, 0.62 * hs, 0.58 * hs,
                 (0.92, 0.72, 0.7), seg=14, rings=10)
    for dx in (-1.75, 1.65):
        for sy in (-1, 1):
            _beam(m, (x + dx * hs, y + sy * 0.68 * hs, 0.28 * hs),
                  (x + dx * hs, y + sy * 0.68 * hs, 1.75 * hs), 0.34 * hs,
                  body, seg=12)
            m.box(x + dx * hs + 0.18 * hs, y + sy * 0.68 * hs, 0.16 * hs,
                  0.78 * hs, 0.55 * hs, 0.32 * hs, _shade(body, 0.68))
    _beam(m, (x - 2.45 * hs, y, 2.55 * hs),
          (x - 3.45 * hs, y, (3.35 if kind == "dog" else 1.25) * hs),
          0.2 * hs, _shade(body, 0.82), seg=9, r2=0.11 * hs)
    return [f"{kind} with head, ears, legs, tail and markings"]


# --- Everyday world objects: food, tech, music, vehicles, animals ------
def _plate(m, x, y, s, r=4.6):
    m.cylinder(x, y, 0, r * s, 0.28 * s, (0.93, 0.94, 0.95), seg=36)
    m.cylinder(x, y, 0.28 * s, (r - 0.7) * s, 0.16 * s, (0.85, 0.88, 0.9),
               seg=36)


def _obj_cake(m, x, y, s, color, rng):
    icing = _c(color, (0.36, 0.2, 0.13))          # chocolate by default
    sponge = _shade(icing, 1.45) if color else (0.55, 0.36, 0.22)
    cream = (0.98, 0.94, 0.86)
    _plate(m, x, y, s, 5.2)
    m.cylinder(x, y, 0.4 * s, 0.55 * s, 0.9 * s, (0.75, 0.77, 0.8), seg=18)
    tiers = [(4.3, 2.5), (3.3, 2.2), (2.3, 1.9)]
    z = 1.3
    for ti, (r, h) in enumerate(tiers):
        m.cylinder(x, y, z * s, r * s, h * s, sponge, seg=40)
        m.cylinder(x, y, (z + h - 0.55) * s, (r + 0.12) * s, 0.62 * s,
                   icing, seg=40)                       # icing cap
        for i in range(26):                             # icing drips
            a = 2 * math.pi * i / 26 + rng.uniform(-0.05, 0.05)
            dl = rng.uniform(0.5, 1.25)
            m.sphere(x + (r + 0.05) * s * math.cos(a),
                     y + (r + 0.05) * s * math.sin(a),
                     (z + h - 0.55 - dl / 2) * s, 0.2 * s, 0.2 * s,
                     dl / 2 * s, icing, seg=8, rings=6)
        for i in range(18):                             # piped cream border
            a = 2 * math.pi * i / 18
            m.sphere(x + (r - 0.35) * s * math.cos(a),
                     y + (r - 0.35) * s * math.sin(a), (z + h + 0.08) * s,
                     0.3 * s, 0.3 * s, 0.26 * s, cream, seg=10, rings=7)
        for i in range(9):                              # cherries
            a = 2 * math.pi * i / 9 + ti
            cx, cy = x + (r - 1.0) * s * math.cos(a), y + (r - 1.0) * s * math.sin(a)
            m.sphere(cx, cy, (z + h + 0.32) * s, 0.34 * s, 0.34 * s,
                     0.34 * s, (0.72, 0.08, 0.14), seg=12, rings=9)
            _beam(m, (cx, cy, (z + h + 0.55) * s),
                  (cx + 0.25 * s, cy, (z + h + 1.0) * s), 0.045 * s,
                  (0.3, 0.2, 0.12), seg=6)
        z += h
    for i in range(7):                                  # candles + flames
        a = 2 * math.pi * i / 7
        cx, cy = x + 1.15 * s * math.cos(a), y + 1.15 * s * math.sin(a)
        m.cylinder(cx, cy, z * s, 0.16 * s, 1.7 * s,
                   rng.choice([(0.9, 0.3, 0.35), (0.25, 0.5, 0.85),
                               (0.95, 0.75, 0.2), (0.4, 0.75, 0.4)]), seg=10)
        m.sphere(cx, cy, (z + 2.0) * s, 0.17 * s, 0.17 * s, 0.34 * s,
                 (1.0, 0.62, 0.12), seg=10, rings=8)
        m.sphere(cx, cy, (z + 1.95) * s, 0.09 * s, 0.09 * s, 0.2 * s,
                 (1.0, 0.9, 0.45), seg=8, rings=6)
    m.sphere(x, y, (z + 0.4) * s, 0.5 * s, 0.5 * s, 0.5 * s,
             (0.72, 0.08, 0.14), seg=14, rings=10)
    return ["three tier cake with icing drips, piped cream, cherries, "
            "seven lit candles and serving plate"]


def _obj_pizza(m, x, y, s, color, rng):
    _plate(m, x, y, s, 5.4)
    m.cylinder(x, y, 0.45 * s, 4.8 * s, 0.55 * s, (0.85, 0.64, 0.36), seg=40)
    m.cylinder(x, y, 0.95 * s, 4.25 * s, 0.3 * s, (0.95, 0.76, 0.3), seg=40)
    for i in range(11):                                 # pepperoni
        a, rr = rng.uniform(0, 6.28), rng.uniform(0.6, 3.5)
        m.cylinder(x + rr * s * math.cos(a), y + rr * s * math.sin(a),
                   1.22 * s, 0.62 * s, 0.18 * s, (0.62, 0.16, 0.14), seg=18)
    for i in range(26):                                 # peppers and herbs
        a, rr = rng.uniform(0, 6.28), rng.uniform(0.4, 3.9)
        m.box(x + rr * s * math.cos(a), y + rr * s * math.sin(a), 1.32 * s,
              0.55 * s, 0.22 * s, 0.14 * s,
              rng.choice([(0.2, 0.55, 0.25), (0.85, 0.3, 0.18),
                          (0.95, 0.85, 0.6)]), rot=rng.uniform(0, 3))
    for i in range(8):                                  # cheese pull slice
        t = i / 7
        m.box(x + (4.6 + 1.6 * t) * s, y, (1.1 + 0.9 * t) * s,
              0.8 * s, (2.4 - 1.7 * t) * s, 0.3 * s, (0.95, 0.76, 0.3))
    return ["pizza with crust, melted cheese, pepperoni, peppers and a "
            "lifted cheesy slice"]


def _obj_burger(m, x, y, s, color, rng):
    _plate(m, x, y, s, 4.4)
    m.cylinder(x, y, 0.45 * s, 3.1 * s, 0.9 * s, (0.88, 0.66, 0.38), seg=32)
    m.cylinder(x, y, 1.3 * s, 3.25 * s, 0.75 * s, (0.4, 0.24, 0.15), seg=32)
    m.box(x, y, 2.2 * s, 5.6 * s, 5.6 * s, 0.22 * s, (0.97, 0.72, 0.2),
          rot=0.5)                                      # cheese slice
    for i in range(14):                                 # lettuce fringe
        a = 2 * math.pi * i / 14
        m.sphere(x + 3.25 * s * math.cos(a), y + 3.25 * s * math.sin(a),
                 2.5 * s, 0.55 * s, 0.55 * s, 0.28 * s, (0.35, 0.7, 0.3),
                 seg=9, rings=6)
    m.cylinder(x, y, 2.65 * s, 3.0 * s, 0.4 * s, (0.8, 0.22, 0.18), seg=32)
    m.sphere(x, y, 3.0 * s, 3.15 * s, 3.15 * s, 1.9 * s, (0.9, 0.68, 0.4),
             seg=32, rings=16)                          # top bun
    for i in range(22):                                 # sesame seeds
        a, rr = rng.uniform(0, 6.28), rng.uniform(0.3, 2.6)
        m.sphere(x + rr * s * math.cos(a), y + rr * s * math.sin(a),
                 (3.0 + 1.9 * math.sqrt(max(0, 1 - (rr / 3.15) ** 2))) * s,
                 0.16 * s, 0.1 * s, 0.08 * s, (0.98, 0.92, 0.75),
                 seg=7, rings=5)
    _beam(m, (x, y, 4.6 * s), (x + 0.4 * s, y, 6.6 * s), 0.07 * s,
          (0.8, 0.7, 0.5), seg=7)
    m.box(x + 0.55 * s, y, 6.8 * s, 1.5 * s, 0.06 * s, 0.9 * s,
          (0.85, 0.2, 0.25))
    return ["burger with bun, sesame seeds, patty, cheese, lettuce, "
            "tomato and flag pick"]


def _obj_icecream(m, x, y, s, color, rng):
    scoop = _c(color, (0.96, 0.62, 0.72))
    m.cone(x, y, 0, 1.9 * s, 5.2 * s, (0.82, 0.6, 0.34), seg=24)
    for i in range(7):                                  # waffle lines
        a = 2 * math.pi * i / 7
        _beam(m, (x + 0.25 * s * math.cos(a), y + 0.25 * s * math.sin(a),
                  0.7 * s),
              (x + 1.85 * s * math.cos(a), y + 1.85 * s * math.sin(a),
               5.0 * s), 0.09 * s, (0.66, 0.45, 0.24), seg=6)
    m.sphere(x, y, 6.3 * s, 2.35 * s, 2.35 * s, 2.1 * s, scoop, seg=28,
             rings=18)
    m.sphere(x + 0.5 * s, y - 0.4 * s, 8.3 * s, 1.7 * s, 1.7 * s, 1.55 * s,
             _shade(scoop, 1.12), seg=24, rings=16)
    for i in range(30):                                 # sprinkles
        a, ph = rng.uniform(0, 6.28), rng.uniform(0.3, 2.4)
        m.sphere(x + 2.3 * s * math.sin(ph) * math.cos(a),
                 y + 2.3 * s * math.sin(ph) * math.sin(a),
                 (6.3 + 2.05 * math.cos(ph)) * s, 0.14 * s, 0.07 * s,
                 0.07 * s, rng.choice([(0.9, 0.25, 0.3), (0.25, 0.55, 0.9),
                                       (0.95, 0.8, 0.2), (0.35, 0.8, 0.4)]),
                 seg=6, rings=4)
    m.sphere(x + 0.5 * s, y - 0.4 * s, 10.1 * s, 0.42 * s, 0.42 * s,
             0.42 * s, (0.72, 0.08, 0.14), seg=12, rings=9)
    return ["ice cream cone with two scoops, sprinkles and cherry"]


def _obj_cup(m, x, y, s, color, rng):
    body = _c(color, (0.92, 0.93, 0.95))
    m.cylinder(x, y, 0, 2.9 * s, 0.25 * s, (0.88, 0.89, 0.9), seg=30)
    m.cylinder(x, y, 0.3 * s, 1.9 * s, 3.4 * s, body, seg=30, r2=2.3 * s)
    m.cylinder(x, y, 3.45 * s, 2.12 * s, 0.22 * s, (0.42, 0.26, 0.16),
               seg=30)                                  # tea or coffee
    for i in range(13):                                 # handle
        a = -1.25 + 2.5 * i / 12
        m.sphere(x + (2.25 + 0.95 * math.cos(a)) * s, y,
                 (2.0 + 1.05 * math.sin(a)) * s, 0.3 * s, 0.3 * s, 0.3 * s,
                 body, seg=9, rings=7)
    for dx in (-0.8, 0.1, 0.9):                         # steam curls
        for i in range(7):
            t = i / 6
            m.sphere(x + (dx + 0.35 * math.sin(t * 5)) * s, y,
                     (4.1 + 2.2 * t) * s, (0.32 - 0.16 * t) * s,
                     (0.32 - 0.16 * t) * s, 0.3 * s, (0.9, 0.93, 0.96),
                     seg=8, rings=6)
    return ["cup of chai or coffee with handle, saucer and steam"]


def _obj_bottle(m, x, y, s, color, rng):
    body = _c(color, (0.35, 0.65, 0.85))
    m.cylinder(x, y, 0, 1.9 * s, 6.4 * s, body, seg=28)
    m.cylinder(x, y, 6.4 * s, 1.9 * s, 1.6 * s, body, seg=28, r2=0.75 * s)
    m.cylinder(x, y, 8.0 * s, 0.75 * s, 1.1 * s, _shade(body, 0.8), seg=20)
    m.cylinder(x, y, 9.0 * s, 0.85 * s, 0.8 * s, (0.85, 0.25, 0.22), seg=20)
    m.cylinder(x, y, 2.2 * s, 1.96 * s, 2.4 * s, (0.95, 0.95, 0.93), seg=28)
    m.cylinder(x, y, 3.0 * s, 1.99 * s, 0.8 * s, (0.85, 0.25, 0.22), seg=28)
    for i in range(5):
        m.cylinder(x, y, (0.7 + i * 0.35) * s, 1.94 * s, 0.12 * s,
                   _shade(body, 0.85), seg=28)
    return ["bottle with shoulder, cap, label and grip rings"]


def _obj_apple(m, x, y, s, color, rng):
    body = _c(color, (0.82, 0.16, 0.18))
    m.sphere(x, y, 2.9 * s, 2.9 * s, 2.9 * s, 2.75 * s, body, seg=30,
             rings=20)
    m.sphere(x - 1.1 * s, y - 1.9 * s, 4.1 * s, 0.85 * s, 0.5 * s, 1.15 * s,
             _shade(body, 1.35), seg=12, rings=9)       # shine
    _beam(m, (x, y, 5.4 * s), (x + 0.5 * s, y, 7.0 * s), 0.16 * s,
          (0.4, 0.27, 0.16), seg=8)
    _leaf(m, x + 1.5 * s, y, 6.7 * s, 2.4 * s, 0.5, 0.5, 0.35,
          (0.25, 0.6, 0.28))
    _plate(m, x, y, s, 4.0)
    return ["shiny fruit with stem, leaf and plate"]


def _obj_flower(m, x, y, s, color, rng):
    petal = _c(color, (0.9, 0.3, 0.45))
    m.cylinder(x, y, 0, 1.7 * s, 2.6 * s, (0.68, 0.36, 0.24), seg=22,
               r2=2.0 * s)
    m.cylinder(x, y, 2.5 * s, 1.85 * s, 0.3 * s, (0.3, 0.22, 0.15), seg=22)
    for k in range(5):
        a = 2 * math.pi * k / 5
        fx, fy = x + 1.5 * s * math.cos(a), y + 1.5 * s * math.sin(a)
        fz = (6.4 + (k % 2) * 1.3) * s
        _beam(m, (x, y, 2.7 * s), (fx, fy, fz - 0.4 * s), 0.11 * s,
              (0.24, 0.5, 0.24), seg=7)
        _leaf(m, (x + fx) / 2, (y + fy) / 2, (2.7 * s + fz) / 2, 1.7 * s,
              0.4, a + 0.8, 0.3, (0.28, 0.58, 0.27))
        for i in range(8):
            pa = 2 * math.pi * i / 8
            m.sphere(fx + 0.95 * s * math.cos(pa), fy + 0.95 * s * math.sin(pa),
                     fz, 0.78 * s, 0.5 * s, 0.3 * s,
                     _jit(rng, petal, 0.08), seg=11, rings=8)
        m.sphere(fx, fy, fz + 0.22 * s, 0.52 * s, 0.52 * s, 0.4 * s,
                 (0.97, 0.78, 0.2), seg=14, rings=10)
    return ["potted flowers with petals, centres, stems and leaves"]


def _screen(m, x, y, z, w, h, s, rng, tilt=0.0):
    m.box(x, y, z, w * s, 0.32 * s, h * s, (0.1, 0.11, 0.13))
    m.box(x, y - 0.2 * s, z, (w - 0.7) * s, 0.1 * s, (h - 0.7) * s,
          (0.25, 0.55, 0.8))
    for i in range(4):                                  # screen content
        m.box(x - w * 0.28 * s, y - 0.27 * s,
              z + (h / 2 - 1.1 - i * (h - 2) / 4) * s,
              w * rng.uniform(0.3, 0.5) * s, 0.06 * s, 0.42 * s,
              rng.choice([(0.95, 0.95, 0.95), (0.5, 0.85, 0.95),
                          (0.98, 0.8, 0.35)]))


def _obj_laptop(m, x, y, s, color, rng):
    body = _c(color, (0.62, 0.65, 0.7))
    m.box(x, y, 0.45 * s, 8.6 * s, 6.0 * s, 0.55 * s, body)
    for r in range(4):                                  # keyboard
        for c in range(11):
            m.box(x + (-3.5 + c * 0.7) * s, y + (1.7 - r * 0.68) * s,
                  0.82 * s, 0.56 * s, 0.52 * s, 0.14 * s, (0.16, 0.17, 0.2))
    m.box(x, y - 1.9 * s, 0.8 * s, 3.0 * s, 1.7 * s, 0.1 * s,
          _shade(body, 0.85))                           # trackpad
    _screen(m, x, y + 3.05 * s, 3.6 * s, 8.6, 6.0, s, rng)
    m.box(x, y + 3.05 * s, 0.85 * s, 8.6 * s, 0.5 * s, 0.5 * s,
          _shade(body, 0.7))                            # hinge
    return ["open laptop with keyboard, trackpad, hinge and glowing screen"]


def _obj_phone(m, x, y, s, color, rng):
    body = _c(color, (0.13, 0.14, 0.18))
    m.box(x, y, 4.4 * s, 4.4 * s, 0.55 * s, 8.8 * s, body)
    m.box(x, y - 0.32 * s, 4.4 * s, 3.9 * s, 0.1 * s, 8.2 * s,
          (0.2, 0.45, 0.75))
    for r in range(4):                                  # app icons
        for c in range(4):
            m.box(x + (-1.35 + c * 0.9) * s, y - 0.4 * s,
                  (7.2 - r * 1.35) * s, 0.68 * s, 0.08 * s, 0.68 * s,
                  rng.choice([(0.9, 0.35, 0.3), (0.3, 0.75, 0.45),
                              (0.95, 0.8, 0.25), (0.55, 0.4, 0.9),
                              (0.95, 0.95, 0.95)]))
    m.cylinder(x, y - 0.4 * s, 8.35 * s, 0.16 * s, 0.1 * s, (0.05, 0.05, 0.08),
               seg=10)
    m.box(x + 2.28 * s, y, 6.6 * s, 0.14 * s, 0.3 * s, 1.4 * s,
          _shade(body, 1.6))
    return ["smartphone with screen, app icons, camera dot and side button"]


def _obj_camera(m, x, y, s, color, rng):
    body = _c(color, (0.14, 0.15, 0.18))
    m.box(x, y, 2.6 * s, 7.6 * s, 3.4 * s, 4.6 * s, body)
    m.box(x - 3.1 * s, y - 0.4 * s, 2.6 * s, 1.6 * s, 3.0 * s, 4.2 * s,
          _shade(body, 1.25))                           # grip
    m.box(x, y, 5.35 * s, 2.6 * s, 2.6 * s, 1.0 * s, body)   # prism hump
    m.cylinder(x + 0.4 * s, y - 1.7 * s, 2.7 * s, 1.85 * s, 0.1 * s, body,
               seg=24)
    for r, zz, col in [(1.7, 0, body), (1.45, 0, (0.25, 0.26, 0.3)),
                       (1.1, 0, (0.12, 0.3, 0.55)), (0.6, 0, (0.4, 0.75, 0.95))]:
        m.sphere(x + 0.4 * s, y - (1.9 + (1.7 - r)) * s, 2.7 * s,
                 r * s, 0.75 * s, r * s, col, seg=24, rings=14)
    m.cylinder(x - 2.6 * s, y, 5.0 * s, 0.65 * s, 0.5 * s, (0.7, 0.72, 0.75),
               seg=16)                                  # dial
    m.box(x + 2.9 * s, y - 1.75 * s, 4.2 * s, 1.1 * s, 0.12 * s, 0.7 * s,
          (0.95, 0.9, 0.7))                             # flash
    return ["camera with lens glass, grip, dial, flash and prism hump"]


def _obj_watch(m, x, y, s, color, rng, wall=False):
    strap = _c(color, (0.45, 0.28, 0.17))
    if not wall:
        for sy in (-1, 1):
            for i in range(5):
                t = i / 4
                m.box(x, y + sy * (2.6 + 2.4 * t) * s,
                      (3.4 - 2.6 * t * t) * s, 2.2 * s, 1.35 * s, 0.32 * s,
                      strap)
    cz = 3.6 * s
    m.cylinder(x, y, cz - 0.35 * s, 2.7 * s, 0.7 * s, (0.78, 0.8, 0.83),
               seg=36)
    m.cylinder(x, y, cz + 0.3 * s, 2.35 * s, 0.18 * s, (0.96, 0.96, 0.94),
               seg=36)
    for i in range(12):
        a = 2 * math.pi * i / 12
        m.box(x + 1.95 * s * math.cos(a), y + 1.95 * s * math.sin(a),
              cz + 0.52 * s, 0.16 * s, 0.42 * s, 0.08 * s, (0.15, 0.15, 0.18),
              rot=a)
    _beam(m, (x, y, cz + 0.55 * s), (x + 1.1 * s, y + 0.9 * s, cz + 0.55 * s),
          0.13 * s, (0.1, 0.1, 0.12), seg=7)            # hour hand
    _beam(m, (x, y, cz + 0.6 * s), (x - 0.5 * s, y + 1.8 * s, cz + 0.6 * s),
          0.09 * s, (0.1, 0.1, 0.12), seg=7)            # minute hand
    _beam(m, (x, y, cz + 0.65 * s), (x + 1.7 * s, y - 0.7 * s, cz + 0.65 * s),
          0.05 * s, (0.85, 0.2, 0.2), seg=6)            # second hand
    m.sphere(x, y, cz + 0.68 * s, 0.22 * s, 0.22 * s, 0.16 * s,
             (0.8, 0.65, 0.2), seg=10, rings=7)
    return ["watch with dial, twelve markers, three hands and strap"]


def _obj_book(m, x, y, s, color, rng):
    cover = _c(color, (0.55, 0.18, 0.2))
    m.box(x, y, 0.75 * s, 6.4 * s, 8.6 * s, 1.5 * s, cover)
    m.box(x + 0.22 * s, y, 0.78 * s, 6.0 * s, 8.2 * s, 1.28 * s,
          (0.96, 0.94, 0.88))                           # pages
    m.box(x, y, 1.56 * s, 6.4 * s, 8.6 * s, 0.16 * s, cover)
    m.box(x, y + 2.2 * s, 1.68 * s, 4.4 * s, 0.85 * s, 0.08 * s,
          (0.92, 0.8, 0.4))                             # title band
    m.box(x, y - 0.4 * s, 1.68 * s, 3.2 * s, 2.6 * s, 0.08 * s,
          _shade(cover, 1.45))                          # cover art
    m.box(x - 3.05 * s, y, 0.78 * s, 0.5 * s, 8.6 * s, 1.56 * s,
          _shade(cover, 0.75))                          # spine
    m.box(x + 1.6 * s, y - 4.9 * s, 1.2 * s, 0.55 * s, 2.2 * s, 0.06 * s,
          (0.85, 0.2, 0.25))                            # bookmark ribbon
    m.box(x + 4.6 * s, y - 1.5 * s, 0.55 * s, 5.4 * s, 7.4 * s, 1.1 * s,
          (0.18, 0.4, 0.62), rot=0.28)                  # second book
    return ["books with cover, pages, spine, title band and bookmark"]


def _obj_tv(m, x, y, s, color, rng):
    _screen(m, x, y, 5.6 * s, 14, 8, s, rng)
    _beam(m, (x - 3.4 * s, y, 0), (x - 0.6 * s, y, 1.7 * s), 0.22 * s,
          (0.15, 0.15, 0.18), seg=8)
    _beam(m, (x + 3.4 * s, y, 0), (x + 0.6 * s, y, 1.7 * s), 0.22 * s,
          (0.15, 0.15, 0.18), seg=8)
    m.box(x + 5.6 * s, y - 2.2 * s, 0.35 * s, 0.8 * s, 2.6 * s, 0.35 * s,
          (0.12, 0.12, 0.15), rot=0.4)                  # remote
    return ["television on stand legs with screen content and remote"]


def _obj_fridge(m, x, y, s, color, rng):
    body = _c(color, (0.82, 0.85, 0.88))
    m.box(x, y, 5.2 * s, 6.4 * s, 5.6 * s, 10.4 * s, body)
    m.box(x, y - 2.86 * s, 7.6 * s, 6.0 * s, 0.14 * s, 4.6 * s,
          _shade(body, 1.06))
    m.box(x, y - 2.86 * s, 2.9 * s, 6.0 * s, 0.14 * s, 4.6 * s,
          _shade(body, 1.03))
    for zz in (7.6, 2.9):
        _beam(m, (x + 2.5 * s, y - 3.15 * s, (zz - 1.5) * s),
              (x + 2.5 * s, y - 3.15 * s, (zz + 1.5) * s), 0.14 * s,
              (0.55, 0.58, 0.62), seg=9)
    for i in range(6):                                  # magnets and note
        m.sphere(x + rng.uniform(-2.4, 1.6) * s, y - 2.98 * s,
                 rng.uniform(6.2, 9.4) * s, 0.2 * s, 0.1 * s, 0.2 * s,
                 rng.choice([(0.9, 0.3, 0.3), (0.3, 0.6, 0.9),
                             (0.95, 0.8, 0.25)]), seg=8, rings=6)
    m.box(x - 1.2 * s, y - 2.96 * s, 8.2 * s, 1.9 * s, 0.08 * s, 2.4 * s,
          (0.97, 0.95, 0.85))
    return ["double door fridge with handles, magnets and note"]


def _obj_fan(m, x, y, s, color, rng):
    body = _c(color, (0.85, 0.86, 0.88))
    m.cylinder(x, y, 0, 2.6 * s, 0.5 * s, _shade(body, 0.8), seg=26)
    _beam(m, (x, y, 0.4 * s), (x, y, 4.6 * s), 0.32 * s, body, seg=12)
    cz = 7.6 * s
    for i in range(3):                                  # blades
        a = 2 * math.pi * i / 3 + 0.5
        m.sphere(x + 1.9 * s * math.cos(a), y - 0.25 * s,
                 cz + 1.9 * s * math.sin(a), 1.75 * s, 0.28 * s, 1.15 * s,
                 (0.65, 0.78, 0.88), seg=16, rings=10)
    for rr in (3.55, 2.9, 2.2):                         # safety grill rings
        for i in range(28):
            a = 2 * math.pi * i / 28
            m.sphere(x + rr * s * math.cos(a), y - 0.62 * s,
                     cz + rr * s * math.sin(a), 0.09 * s, 0.09 * s, 0.09 * s,
                     (0.6, 0.62, 0.66), seg=6, rings=4)
    m.sphere(x, y - 0.7 * s, cz, 0.75 * s, 0.6 * s, 0.75 * s, body,
             seg=16, rings=11)
    return ["pedestal fan with three blades, grill rings and stand"]


def _obj_guitar(m, x, y, s, color, rng):
    body = _c(color, (0.78, 0.52, 0.28))
    m.sphere(x, y - 2.6 * s, 0.85 * s, 3.5 * s, 3.1 * s, 0.85 * s, body,
             seg=30, rings=18)                          # lower bout
    m.sphere(x, y + 0.9 * s, 0.85 * s, 2.7 * s, 2.5 * s, 0.85 * s, body,
             seg=28, rings=16)                          # upper bout
    m.cylinder(x, y - 0.4 * s, 1.68 * s, 1.05 * s, 0.12 * s, (0.1, 0.08, 0.07),
               seg=26)                                  # sound hole
    m.box(x, y - 3.4 * s, 1.72 * s, 2.6 * s, 0.55 * s, 0.22 * s,
          (0.3, 0.2, 0.14))                             # bridge
    m.box(x, y + 5.6 * s, 0.95 * s, 1.15 * s, 6.4 * s, 0.5 * s,
          (0.45, 0.3, 0.18))                            # neck
    m.box(x, y + 5.6 * s, 1.28 * s, 1.0 * s, 6.4 * s, 0.16 * s,
          (0.24, 0.16, 0.11))                           # fretboard
    for i in range(7):
        m.box(x, y + (3.0 + i * 0.85) * s, 1.4 * s, 1.02 * s, 0.09 * s,
              0.06 * s, (0.8, 0.8, 0.78))
    m.box(x, y + 9.6 * s, 0.95 * s, 1.5 * s, 1.9 * s, 0.5 * s,
          _shade(body, 0.8))                            # headstock
    for i in range(6):
        sx = -0.42 + i * 0.17
        _beam(m, (x + sx * s, y - 3.4 * s, 1.95 * s),
              (x + sx * s, y + 9.4 * s, 1.5 * s), 0.028 * s,
              (0.9, 0.9, 0.88), seg=5)
        m.sphere(x + (0.95 if i % 2 else -0.95) * s,
                 y + (8.9 + (i // 2) * 0.6) * s, 0.95 * s, 0.22 * s,
                 0.22 * s, 0.22 * s, (0.85, 0.85, 0.82), seg=8, rings=6)
    return ["guitar with two bouts, sound hole, frets, six strings and "
            "tuning pegs"]


def _obj_piano(m, x, y, s, color, rng):
    body = _c(color, (0.12, 0.12, 0.15))
    m.box(x, y + 1.2 * s, 3.4 * s, 13 * s, 5.4 * s, 3.6 * s, body)
    m.box(x, y - 2.2 * s, 3.1 * s, 12.6 * s, 2.2 * s, 0.7 * s,
          (0.96, 0.96, 0.94))                           # white keys bed
    for i in range(28):
        m.box(x + (-5.9 + i * 0.44) * s, y - 2.5 * s, 3.5 * s, 0.36 * s,
              1.7 * s, 0.16 * s, (0.98, 0.98, 0.96))
        if i % 7 not in (2, 6):
            m.box(x + (-5.68 + i * 0.44) * s, y - 1.85 * s, 3.66 * s,
                  0.26 * s, 1.05 * s, 0.2 * s, (0.06, 0.06, 0.08))
    m.box(x, y + 0.6 * s, 5.6 * s, 5.2 * s, 0.18 * s, 2.6 * s,
          (0.97, 0.95, 0.88))                           # sheet music
    for sx in (-5.6, 5.6):
        m.box(x + sx * s, y + 1.0 * s, 0.85 * s, 0.9 * s, 4.6 * s, 1.7 * s,
              body)
    m.box(x, y - 5.2 * s, 1.9 * s, 5.6 * s, 1.9 * s, 0.55 * s,
          (0.5, 0.2, 0.22))                             # bench cushion
    for sx in (-2.4, 2.4):
        for sy in (-0.7, 0.7):
            _beam(m, (x + sx * s, y + (-5.2 + sy) * s, 0),
                  (x + sx * s, y + (-5.2 + sy) * s, 1.65 * s), 0.16 * s,
                  body, seg=8)
    return ["piano with white and black keys, sheet music and bench"]


def _wheel(m, cx, cy, cz, r, s, tyre=(0.1, 0.1, 0.12), spokes=10):
    for i in range(26):
        a = 2 * math.pi * i / 26
        m.sphere(cx + r * s * math.cos(a), cy, cz + r * s * math.sin(a),
                 0.3 * s, 0.3 * s, 0.3 * s, tyre, seg=8, rings=6)
    for i in range(spokes):
        a = 2 * math.pi * i / spokes
        _beam(m, (cx, cy, cz),
              (cx + r * s * math.cos(a), cy, cz + r * s * math.sin(a)),
              0.06 * s, (0.82, 0.84, 0.86), seg=5)
    m.sphere(cx, cy, cz, 0.34 * s, 0.4 * s, 0.34 * s, (0.6, 0.62, 0.66),
             seg=10, rings=8)


def _obj_bicycle(m, x, y, s, color, rng):
    frame = _c(color, (0.82, 0.22, 0.22))
    rear, front = (x - 5.2 * s, y, 3.1 * s), (x + 5.2 * s, y, 3.1 * s)
    _wheel(m, *rear, 3.1, s)
    _wheel(m, *front, 3.1, s)
    seat, head, crank = ((x - 1.7 * s, y, 7.3 * s), (x + 4.1 * s, y, 7.0 * s),
                         (x - 0.2 * s, y, 2.9 * s))
    for p1, p2 in [(rear, seat), (seat, head), (head, crank), (crank, seat),
                   (crank, rear), (head, front)]:
        _beam(m, p1, p2, 0.17 * s, frame, seg=9)
    _beam(m, seat, (x - 1.9 * s, y, 8.15 * s), 0.14 * s, (0.6, 0.62, 0.66),
          seg=8)
    m.box(x - 2.1 * s, y, 8.35 * s, 2.2 * s, 1.15 * s, 0.42 * s,
          (0.2, 0.14, 0.1))                             # saddle
    _beam(m, head, (x + 3.8 * s, y, 8.5 * s), 0.14 * s, (0.6, 0.62, 0.66),
          seg=8)
    _beam(m, (x + 3.8 * s, y - 1.9 * s, 8.6 * s),
          (x + 3.8 * s, y + 1.9 * s, 8.6 * s), 0.14 * s, (0.2, 0.2, 0.22),
          seg=8)                                        # handlebar
    m.cylinder(crank[0], y - 0.25 * s, crank[2] - 0.95 * s, 0.95 * s,
               0.16 * s, (0.55, 0.57, 0.6), seg=20)
    for dx, dz in [(1.3, 1.1), (-1.3, -1.1)]:           # pedals
        _beam(m, crank, (crank[0] + dx * s, y + 0.55 * s, crank[2] + dz * s),
              0.11 * s, (0.4, 0.42, 0.45), seg=7)
        m.box(crank[0] + dx * s, y + 0.85 * s, crank[2] + dz * s, 1.1 * s,
              0.65 * s, 0.2 * s, (0.15, 0.15, 0.17))
    m.box(x + 5.6 * s, y, 6.4 * s, 1.9 * s, 2.6 * s, 2.2 * s,
          (0.72, 0.55, 0.34))                           # front basket
    return ["bicycle with spoked wheels, frame, saddle, handlebar, pedals "
            "and basket"]


def _obj_motorcycle(m, x, y, s, color, rng):
    body = _c(color, (0.16, 0.3, 0.62))
    rear, front = (x - 5.0 * s, y, 2.7 * s), (x + 5.2 * s, y, 2.7 * s)
    _wheel(m, *rear, 2.7, s, spokes=7)
    _wheel(m, *front, 2.7, s, spokes=7)
    m.sphere(x + 0.7 * s, y, 6.1 * s, 2.7 * s, 1.25 * s, 1.35 * s, body,
             seg=22, rings=14)                          # fuel tank
    m.box(x - 3.0 * s, y, 6.35 * s, 4.4 * s, 1.7 * s, 0.75 * s,
          (0.13, 0.13, 0.15))                           # seat
    m.box(x - 0.4 * s, y, 3.3 * s, 3.4 * s, 1.9 * s, 2.5 * s,
          (0.45, 0.47, 0.5))                            # engine
    for i in range(4):
        m.box(x - 0.4 * s, y - 1.0 * s, (2.5 + i * 0.55) * s, 3.0 * s,
              0.12 * s, 0.3 * s, (0.3, 0.32, 0.35))
    _beam(m, (x + 3.4 * s, y, 7.6 * s), front, 0.24 * s, (0.7, 0.72, 0.75),
          seg=10)                                       # front fork
    _beam(m, (x + 3.4 * s, y - 2.0 * s, 8.1 * s),
          (x + 3.4 * s, y + 2.0 * s, 8.1 * s), 0.16 * s, (0.18, 0.18, 0.2),
          seg=8)
    m.sphere(x + 3.9 * s, y, 6.9 * s, 0.55 * s, 0.85 * s, 0.85 * s,
             (0.98, 0.92, 0.7), seg=14, rings=10)       # headlight
    _beam(m, (x - 0.8 * s, y - 1.15 * s, 2.6 * s),
          (x - 5.4 * s, y - 1.3 * s, 3.6 * s), 0.34 * s, (0.78, 0.8, 0.83),
          seg=12, r2=0.42 * s)                          # exhaust
    m.box(x - 6.1 * s, y, 6.9 * s, 0.5 * s, 1.8 * s, 1.0 * s,
          (0.85, 0.2, 0.2))
    for sy in (-1, 1):                                  # mirrors
        _beam(m, (x + 3.4 * s, y + sy * 1.8 * s, 8.1 * s),
              (x + 3.1 * s, y + sy * 2.5 * s, 9.3 * s), 0.09 * s,
              (0.2, 0.2, 0.22), seg=6)
        m.box(x + 3.1 * s, y + sy * 2.6 * s, 9.5 * s, 0.18 * s, 1.15 * s,
              0.8 * s, (0.75, 0.85, 0.92))
    return ["motorcycle with tank, seat, engine, exhaust, headlight and "
            "mirrors"]


def _obj_shoe(m, x, y, s, color, rng):
    body = _c(color, (0.88, 0.3, 0.28))
    m.box(x, y, 0.55 * s, 9.6 * s, 3.7 * s, 1.1 * s, (0.96, 0.96, 0.95))
    m.box(x, y, 1.25 * s, 9.6 * s, 3.75 * s, 0.35 * s, _shade(body, 0.8))
    m.sphere(x + 2.6 * s, y, 2.0 * s, 2.9 * s, 1.8 * s, 1.25 * s, body,
             seg=22, rings=14)                          # toe box
    m.box(x - 1.6 * s, y, 2.6 * s, 5.6 * s, 3.35 * s, 2.6 * s, body)
    m.box(x - 4.1 * s, y, 3.3 * s, 1.7 * s, 3.3 * s, 4.0 * s,
          _shade(body, 0.88))                           # heel collar
    m.box(x - 2.2 * s, y, 4.15 * s, 3.6 * s, 2.2 * s, 0.5 * s,
          (0.16, 0.16, 0.2))                            # tongue opening
    for i in range(5):                                  # laces
        lx = x + (-3.2 + i * 1.05) * s
        _beam(m, (lx, y - 1.35 * s, (4.0 - i * 0.28) * s),
              (lx + 0.75 * s, y + 1.35 * s, (3.85 - i * 0.28) * s), 0.13 * s,
              (0.97, 0.97, 0.96), seg=7)
        _beam(m, (lx, y + 1.35 * s, (4.0 - i * 0.28) * s),
              (lx + 0.75 * s, y - 1.35 * s, (3.85 - i * 0.28) * s), 0.13 * s,
              (0.97, 0.97, 0.96), seg=7)
    m.box(x - 0.6 * s, y - 1.92 * s, 2.5 * s, 5.2 * s, 0.12 * s, 0.85 * s,
          (0.97, 0.97, 0.96), rot=0.0)                  # side stripe
    return ["sneaker with sole, toe box, collar, tongue and criss cross laces"]


def _obj_hat(m, x, y, s, color, rng):
    body = _c(color, (0.2, 0.42, 0.72))
    m.cylinder(x, y, 0.7 * s, 4.1 * s, 0.35 * s, _shade(body, 0.85), seg=32)
    m.sphere(x, y, 1.0 * s, 3.1 * s, 3.1 * s, 2.5 * s, body, seg=30,
             rings=16)
    m.cylinder(x, y, 1.05 * s, 3.14 * s, 0.85 * s, _shade(body, 0.68), seg=32)
    m.sphere(x, y, 3.55 * s, 0.45 * s, 0.45 * s, 0.4 * s, _shade(body, 1.25),
             seg=12, rings=9)
    m.box(x, y - 4.6 * s, 0.85 * s, 4.6 * s, 2.6 * s, 0.3 * s,
          _shade(body, 0.92))                           # cap peak
    return ["hat with brim, crown, band, button and peak"]


def _obj_bag(m, x, y, s, color, rng):
    body = _c(color, (0.25, 0.45, 0.75))
    m.box(x, y, 3.6 * s, 6.6 * s, 3.9 * s, 7.2 * s, body)
    m.sphere(x, y, 7.2 * s, 3.3 * s, 1.95 * s, 1.1 * s, body, seg=22,
             rings=12)
    m.box(x, y - 2.25 * s, 2.9 * s, 4.6 * s, 0.85 * s, 4.4 * s,
          _shade(body, 0.82))                           # front pocket
    m.box(x, y - 2.72 * s, 4.6 * s, 4.6 * s, 0.12 * s, 0.35 * s,
          (0.15, 0.15, 0.18))                           # zip
    for sx in (-1.9, 1.9):                              # shoulder straps
        for i in range(8):
            t = i / 7
            m.sphere(x + sx * s, y + (2.1 + 1.15 * math.sin(t * math.pi)) * s,
                     (0.8 + 6.2 * t) * s, 0.55 * s, 0.32 * s, 0.55 * s,
                     _shade(body, 0.65), seg=9, rings=7)
    for i in range(7):                                  # top handle
        a = math.pi * i / 6
        m.sphere(x + 1.25 * s * math.cos(a), y,
                 (8.0 + 1.0 * math.sin(a)) * s, 0.3 * s, 0.3 * s, 0.3 * s,
                 _shade(body, 0.65), seg=8, rings=6)
    m.box(x, y - 2.72 * s, 2.6 * s, 2.0 * s, 0.1 * s, 1.5 * s,
          (0.97, 0.8, 0.3))                             # badge
    return ["backpack with front pocket, zip, shoulder straps and handle"]


def _obj_umbrella(m, x, y, s, color, rng):
    canopy = _c(color, (0.85, 0.25, 0.3))
    _beam(m, (x, y, 0.6 * s), (x, y, 9.6 * s), 0.17 * s, (0.35, 0.35, 0.38),
          seg=10)
    for i in range(9):                                  # curved handle
        a = math.pi * i / 8
        m.sphere(x + 0.85 * s * math.sin(a), y,
                 (0.85 - 0.85 * math.cos(a)) * s, 0.2 * s, 0.2 * s, 0.2 * s,
                 (0.3, 0.2, 0.14), seg=8, rings=6)
    for i in range(10):                                 # canopy panels
        a = 2 * math.pi * i / 10
        col = canopy if i % 2 == 0 else _shade(canopy, 1.3)
        m.sphere(x + 3.1 * s * math.cos(a), y + 3.1 * s * math.sin(a),
                 8.15 * s, 2.35 * s, 2.35 * s, 1.55 * s, col, seg=16,
                 rings=10)
        _beam(m, (x, y, 9.3 * s),
              (x + 5.6 * s * math.cos(a), y + 5.6 * s * math.sin(a),
               7.15 * s), 0.07 * s, (0.3, 0.3, 0.33), seg=6)
        m.sphere(x + 5.65 * s * math.cos(a), y + 5.65 * s * math.sin(a),
                 7.1 * s, 0.2 * s, 0.2 * s, 0.2 * s, (0.85, 0.85, 0.82),
                 seg=8, rings=6)
    m.sphere(x, y, 9.55 * s, 2.6 * s, 2.6 * s, 1.35 * s, canopy, seg=24,
             rings=14)
    _beam(m, (x, y, 10.4 * s), (x, y, 11.5 * s), 0.11 * s, (0.6, 0.62, 0.65),
          seg=8)
    return ["umbrella with panelled canopy, ribs, tips and curved handle"]


def _obj_gift(m, x, y, s, color, rng):
    body = _c(color, (0.72, 0.2, 0.35))
    ribbon = (0.97, 0.8, 0.3)
    m.box(x, y, 2.7 * s, 7.2 * s, 7.2 * s, 5.4 * s, body)
    m.box(x, y, 5.75 * s, 7.8 * s, 7.8 * s, 1.1 * s, _shade(body, 1.14))
    m.box(x, y, 3.1 * s, 1.5 * s, 7.9 * s, 6.3 * s, ribbon)
    m.box(x, y, 3.1 * s, 7.9 * s, 1.5 * s, 6.3 * s, ribbon)
    for sx in (-1, 1):                                  # bow loops
        m.sphere(x + sx * 1.55 * s, y, 7.15 * s, 1.65 * s, 0.75 * s,
                 0.85 * s, ribbon, seg=16, rings=11)
        m.box(x + sx * 2.2 * s, y + 1.4 * s, 6.15 * s, 1.1 * s, 2.6 * s,
              0.16 * s, ribbon, rot=sx * 0.5)
    m.sphere(x, y, 7.0 * s, 0.62 * s, 0.62 * s, 0.55 * s, _shade(ribbon, 0.9),
             seg=12, rings=9)
    return ["gift box with lid, ribbon cross and bow"]


def _obj_balloon(m, x, y, s, color, rng):
    cols = [(0.88, 0.28, 0.3), (0.28, 0.55, 0.9), (0.97, 0.8, 0.25),
            (0.4, 0.8, 0.45), (0.9, 0.45, 0.75)]
    if color:
        cols = [_c(color, cols[0])] + cols[1:]
    for i, col in enumerate(cols):
        a = 2 * math.pi * i / len(cols)
        bx, by = x + 2.3 * s * math.cos(a), y + 2.3 * s * math.sin(a)
        bz = (9.6 + (i % 2) * 1.5) * s
        m.sphere(bx, by, bz, 2.05 * s, 2.05 * s, 2.55 * s, col, seg=24,
                 rings=16)
        m.sphere(bx - 0.75 * s, by - 1.35 * s, bz + 1.0 * s, 0.5 * s,
                 0.35 * s, 0.8 * s, _shade(col, 1.45), seg=10, rings=8)
        m.cone(bx, by, bz - 3.0 * s, 0.32 * s, 0.55 * s, _shade(col, 0.8),
               seg=10)
        for j in range(9):                              # wavy string
            t = j / 8
            m.sphere(bx + (x - bx) * t + 0.35 * s * math.sin(t * 9 + i),
                     by + (y - by) * t, (bz - 3.0 * s) * (1 - t) + 1.2 * s * t,
                     0.055 * s, 0.055 * s, 0.16 * s, (0.75, 0.75, 0.78),
                     seg=5, rings=4)
    m.sphere(x, y, 1.1 * s, 0.5 * s, 0.5 * s, 0.5 * s, (0.85, 0.7, 0.3),
             seg=12, rings=9)
    return ["bunch of five balloons with shine, knots and strings"]


def _obj_kite(m, x, y, s, color, rng):
    body = _c(color, (0.9, 0.45, 0.18))
    top, right = (x, y, 11.5 * s), (x + 4.6 * s, y, 7.6 * s)
    bottom, left = (x, y - 0.8 * s, 2.6 * s), (x - 4.6 * s, y, 7.6 * s)
    _quad(m, [top, right, (x, y, 7.6 * s)], body, double=True)
    _quad(m, [top, (x, y, 7.6 * s), left], _shade(body, 1.25), double=True)
    _quad(m, [left, (x, y, 7.6 * s), bottom], (0.25, 0.55, 0.9), double=True)
    _quad(m, [(x, y, 7.6 * s), right, bottom], (0.95, 0.8, 0.25), double=True)
    _beam(m, top, bottom, 0.09 * s, (0.55, 0.4, 0.25), seg=6)
    _beam(m, left, right, 0.09 * s, (0.55, 0.4, 0.25), seg=6)
    for i in range(7):                                  # tail bows
        t = i / 6
        tx, tz = x + 1.7 * s * math.sin(t * 5.5), (2.6 - 2.2 * t) * s
        m.box(tx, y - (0.8 + 0.7 * t) * s, tz, 1.15 * s, 0.12 * s, 0.55 * s,
              rng.choice([(0.88, 0.3, 0.35), (0.3, 0.7, 0.45),
                          (0.95, 0.8, 0.3)]), rot=t * 2)
    return ["diamond kite with four colour panels, spars and bow tail"]


def _obj_trophy(m, x, y, s, color, rng):
    gold = _c(color, (0.85, 0.66, 0.18))
    m.box(x, y, 0.55 * s, 5.2 * s, 5.2 * s, 1.1 * s, (0.2, 0.14, 0.1))
    m.box(x, y - 2.66 * s, 0.55 * s, 3.4 * s, 0.1 * s, 0.7 * s,
          (0.92, 0.85, 0.6))
    m.cylinder(x, y, 1.1 * s, 0.85 * s, 2.0 * s, gold, seg=20)
    m.cylinder(x, y, 3.0 * s, 2.0 * s, 0.6 * s, gold, seg=24, r2=1.15 * s)
    m.cylinder(x, y, 3.55 * s, 1.5 * s, 3.4 * s, gold, seg=30, r2=3.0 * s)
    m.cylinder(x, y, 6.9 * s, 3.05 * s, 0.4 * s, _shade(gold, 1.18), seg=30)
    for sx in (-1, 1):                                  # handles
        for i in range(9):
            a = -1.35 + 2.7 * i / 8
            m.sphere(x + sx * (2.9 + 1.15 * math.cos(a)) * s, y,
                     (5.55 + 1.65 * math.sin(a)) * s, 0.34 * s, 0.34 * s,
                     0.34 * s, gold, seg=9, rings=7)
    m.sphere(x, y, 7.75 * s, 0.85 * s, 0.85 * s, 0.85 * s,
             _shade(gold, 1.25), seg=16, rings=12)
    return ["gold trophy cup with handles, stem, base and plaque"]


def _obj_crown(m, x, y, s, color, rng):
    gold = _c(color, (0.87, 0.68, 0.2))
    m.cylinder(x, y, 0, 3.6 * s, 1.7 * s, gold, seg=36, r2=3.35 * s)
    m.cylinder(x, y, 0.25 * s, 3.66 * s, 0.5 * s, _shade(gold, 0.82), seg=36)
    for i in range(8):
        a = 2 * math.pi * i / 8
        px, py = x + 3.35 * s * math.cos(a), y + 3.35 * s * math.sin(a)
        m.cone(px, py, 1.6 * s, 0.78 * s, 2.6 * s, gold, seg=12)
        m.sphere(px, py, 4.45 * s, 0.42 * s, 0.42 * s, 0.42 * s,
                 _shade(gold, 1.25), seg=12, rings=9)
        m.sphere(x + 3.68 * s * math.cos(a + 0.39),
                 y + 3.68 * s * math.sin(a + 0.39), 0.95 * s, 0.34 * s,
                 0.34 * s, 0.34 * s,
                 rng.choice([(0.85, 0.15, 0.25), (0.2, 0.45, 0.9),
                             (0.2, 0.75, 0.4)]), seg=10, rings=8)
    m.sphere(x, y, 2.1 * s, 2.5 * s, 2.5 * s, 1.5 * s, (0.62, 0.14, 0.3),
             seg=24, rings=14)                          # velvet cap
    return ["crown with eight points, gold balls, gems and velvet cap"]


def _obj_diamond(m, x, y, s, color, rng):
    gem = _c(color, (0.62, 0.88, 0.97))
    m.cone(x, y, 0.4 * s, 3.6 * s, 5.6 * s, _shade(gem, 0.82), seg=8)
    # cone points up; flip look with a faceted top table and crown ring
    m.cylinder(x, y, 5.9 * s, 3.65 * s, 1.1 * s, gem, seg=8, r2=2.5 * s)
    m.cylinder(x, y, 7.0 * s, 2.5 * s, 0.35 * s, _shade(gem, 1.18), seg=8)
    for i in range(8):
        a = 2 * math.pi * i / 8
        _beam(m, (x, y, 0.5 * s),
              (x + 3.55 * s * math.cos(a), y + 3.55 * s * math.sin(a),
               6.0 * s), 0.07 * s, (0.97, 0.99, 1.0), seg=5)
    m.sphere(x - 1.5 * s, y - 2.6 * s, 6.6 * s, 0.55 * s, 0.3 * s, 0.9 * s,
             (1.0, 1.0, 1.0), seg=10, rings=8)
    return ["faceted diamond with crown, table and sparkle edges"]


def _obj_snowman(m, x, y, s, color, rng):
    snow = (0.96, 0.97, 0.99)
    m.sphere(x, y, 2.4 * s, 3.4 * s, 3.4 * s, 2.6 * s, snow, seg=30, rings=18)
    m.sphere(x, y, 6.0 * s, 2.45 * s, 2.45 * s, 2.25 * s, snow, seg=28,
             rings=17)
    m.sphere(x, y, 9.1 * s, 1.75 * s, 1.75 * s, 1.65 * s, snow, seg=26,
             rings=16)
    for sx in (-0.62, 0.62):
        m.sphere(x + sx * s, y - 1.62 * s, 9.55 * s, 0.19 * s, 0.19 * s,
                 0.19 * s, (0.08, 0.08, 0.1), seg=9, rings=7)
    m.cone(x, y - 2.5 * s, 8.85 * s, 0.34 * s, 0.4 * s, (0.95, 0.5, 0.15),
           seg=12)
    _beam(m, (x, y - 1.7 * s, 9.0 * s), (x, y - 3.6 * s, 8.95 * s), 0.3 * s,
          (0.95, 0.5, 0.15), seg=10, r2=0.05 * s)       # carrot nose
    for i in range(5):
        a = -0.9 + 1.8 * i / 4
        m.sphere(x + 0.95 * s * math.sin(a), y - 1.55 * s,
                 (8.45 - 0.35 * math.cos(a)) * s, 0.11 * s, 0.11 * s,
                 0.11 * s, (0.1, 0.1, 0.12), seg=7, rings=5)
    for zz in (6.7, 5.8, 4.9):
        m.sphere(x, y - 2.42 * s, zz * s, 0.24 * s, 0.24 * s, 0.24 * s,
                 (0.1, 0.1, 0.12), seg=9, rings=7)
    scarf = _c(color, (0.85, 0.22, 0.28))
    m.cylinder(x, y, 7.55 * s, 1.85 * s, 0.75 * s, scarf, seg=26)
    m.box(x + 1.5 * s, y - 1.7 * s, 6.3 * s, 1.05 * s, 0.35 * s, 2.4 * s,
          scarf)
    m.cylinder(x, y, 10.55 * s, 1.85 * s, 0.28 * s, (0.12, 0.12, 0.15),
               seg=26)
    m.cylinder(x, y, 10.8 * s, 1.25 * s, 1.7 * s, (0.12, 0.12, 0.15), seg=26)
    for sx in (-1, 1):                                  # twig arms
        _beam(m, (x + sx * 2.2 * s, y, 6.6 * s),
              (x + sx * 5.4 * s, y, 8.3 * s), 0.17 * s, (0.42, 0.3, 0.2),
              seg=8, r2=0.09 * s)
        for dz in (0.7, 1.25):
            _beam(m, (x + sx * 4.6 * s, y, 7.9 * s),
                  (x + sx * 5.7 * s, y, (7.9 + dz) * s), 0.08 * s,
                  (0.42, 0.3, 0.2), seg=6)
    return ["snowman with carrot nose, coal eyes and buttons, scarf, hat "
            "and twig arms"]


def _obj_cat(m, x, y, s, color, rng):
    fur = _c(color, (0.92, 0.6, 0.32))
    m.sphere(x, y, 2.5 * s, 3.1 * s, 1.85 * s, 1.9 * s, fur, seg=26, rings=16)
    m.sphere(x + 3.1 * s, y, 4.1 * s, 1.65 * s, 1.55 * s, 1.5 * s, fur,
             seg=24, rings=16)
    for sy in (-0.95, 0.95):                            # ears
        m.cone(x + 2.85 * s, y + sy * s, 5.25 * s, 0.62 * s, 1.25 * s, fur,
               seg=12)
        m.cone(x + 2.8 * s, y + sy * s, 5.4 * s, 0.34 * s, 0.8 * s,
               (0.95, 0.65, 0.7), seg=10)
    for sy in (-0.68, 0.68):
        m.sphere(x + 4.55 * s, y + sy * s, 4.45 * s, 0.24 * s, 0.24 * s,
                 0.3 * s, (0.15, 0.45, 0.25), seg=10, rings=8)
    m.sphere(x + 4.75 * s, y, 3.85 * s, 0.28 * s, 0.36 * s, 0.22 * s,
             (0.92, 0.5, 0.55), seg=10, rings=8)
    for sy in (-1, 1):                                  # whiskers
        for dz in (-0.22, 0.05, 0.3):
            _beam(m, (x + 4.6 * s, y + sy * 0.45 * s, (3.85 + dz) * s),
                  (x + 5.7 * s, y + sy * 1.75 * s, (3.8 + dz * 1.6) * s),
                  0.035 * s, (0.95, 0.95, 0.95), seg=5)
    for dx in (-2.1, 2.0):
        for sy in (-1.15, 1.15):
            _beam(m, (x + dx * s, y + sy * s, 0.25 * s),
                  (x + dx * s, y + sy * s, 1.9 * s), 0.42 * s, fur, seg=11)
            m.sphere(x + dx * s + 0.3 * s, y + sy * s, 0.32 * s, 0.62 * s,
                     0.5 * s, 0.32 * s, _shade(fur, 1.18), seg=11, rings=8)
    for i in range(9):                                  # tail curve
        t = i / 8
        m.sphere(x + (-3.0 - 1.6 * math.sin(t * 2.4)) * s, y,
                 (3.2 + 3.4 * t) * s, 0.4 * s, 0.4 * s, 0.4 * s,
                 _shade(fur, 0.9), seg=10, rings=8)
    for i in range(5):                                  # stripes
        m.box(x + (-1.8 + i * 0.95) * s, y, 4.28 * s, 0.42 * s, 2.6 * s,
              0.35 * s, _shade(fur, 0.68))
    return ["cat with ears, green eyes, whiskers, stripes, paws and tail"]


def _obj_fish(m, x, y, s, color, rng):
    body = _c(color, (0.95, 0.55, 0.2))
    m.sphere(x, y, 3.6 * s, 4.6 * s, 1.5 * s, 2.2 * s, body, seg=30, rings=18)
    for i in range(6):                                  # scales bands
        m.sphere(x + (-3.2 + i * 1.25) * s, y, 3.6 * s, 0.55 * s, 1.52 * s,
                 2.18 * s, _shade(body, 0.82 if i % 2 else 1.12), seg=14,
                 rings=10)
    for sy in (-1, 1):                                  # tail fin
        _quad(m, [(x - 4.4 * s, y, 3.6 * s), (x - 7.0 * s, y + sy * 0.3 * s,
                   6.0 * s), (x - 6.6 * s, y, 3.6 * s)],
              _shade(body, 1.2), double=True)
        _quad(m, [(x - 4.4 * s, y, 3.6 * s), (x - 6.6 * s, y, 3.6 * s),
                  (x - 7.0 * s, y + sy * 0.3 * s, 1.2 * s)],
              _shade(body, 1.2), double=True)
        m.sphere(x + 3.55 * s, y + sy * 1.28 * s, 4.25 * s, 0.34 * s,
                 0.2 * s, 0.34 * s, (0.08, 0.08, 0.1), seg=10, rings=8)
        _quad(m, [(x + 0.6 * s, y + sy * 1.35 * s, 2.9 * s),
                  (x - 1.3 * s, y + sy * 2.7 * s, 1.9 * s),
                  (x - 0.9 * s, y + sy * 1.3 * s, 3.7 * s)],
              _shade(body, 1.25), double=True)          # side fin
    _quad(m, [(x - 1.8 * s, y, 5.5 * s), (x + 0.8 * s, y, 5.7 * s),
              (x - 0.4 * s, y, 7.3 * s)], _shade(body, 1.2), double=True)
    for i in range(7):                                  # bubbles
        m.sphere(x + (5.2 + rng.uniform(0, 1.6)) * s,
                 y + rng.uniform(-1.4, 1.4) * s,
                 rng.uniform(4.4, 8.6) * s, rng.uniform(0.22, 0.5) * s,
                 rng.uniform(0.22, 0.5) * s, rng.uniform(0.22, 0.5) * s,
                 (0.75, 0.9, 0.97), seg=10, rings=8)
    return ["fish with scales, tail and side fins, eyes and bubbles"]


def _obj_bird(m, x, y, s, color, rng):
    body = _c(color, (0.25, 0.62, 0.42))
    m.sphere(x, y, 3.4 * s, 2.9 * s, 1.9 * s, 2.3 * s, body, seg=28, rings=18)
    m.sphere(x + 1.2 * s, y, 2.9 * s, 2.0 * s, 1.55 * s, 1.7 * s,
             _shade(body, 1.35), seg=22, rings=14)      # breast
    m.sphere(x + 2.9 * s, y, 5.6 * s, 1.55 * s, 1.45 * s, 1.45 * s, body,
             seg=24, rings=16)
    _beam(m, (x + 4.2 * s, y, 5.45 * s), (x + 6.1 * s, y, 5.15 * s), 0.5 * s,
          (0.95, 0.55, 0.18), seg=12, r2=0.06 * s)      # beak
    for sy in (-1.28, 1.28):
        m.sphere(x + 3.55 * s, y + sy * s, 6.05 * s, 0.26 * s, 0.18 * s,
                 0.26 * s, (0.07, 0.07, 0.09), seg=10, rings=8)
        m.sphere(x - 0.3 * s, y + sy * 1.55 * s, 3.9 * s, 2.5 * s, 0.5 * s,
                 1.65 * s, _shade(body, 0.78), seg=20, rings=12)   # wing
        for i in range(4):
            m.box(x + (-1.9 + i * 0.75) * s, y + sy * 2.0 * s,
                  (3.0 + i * 0.22) * s, 0.62 * s, 0.14 * s, 1.15 * s,
                  _shade(body, 0.62))
    for i in range(5):                                  # tail feathers
        _beam(m, (x - 2.6 * s, y + (-0.8 + i * 0.4) * s, 3.1 * s),
              (x - 6.4 * s, y + (-1.5 + i * 0.75) * s, 1.7 * s), 0.3 * s,
              _shade(body, 0.7 + i * 0.09), seg=8, r2=0.16 * s)
    for sy in (-0.75, 0.75):
        _beam(m, (x + 0.7 * s, y + sy * s, 0), (x + 0.7 * s, y + sy * s,
              1.6 * s), 0.13 * s, (0.9, 0.6, 0.25), seg=7)
        for a in (-0.7, 0, 0.7):
            _beam(m, (x + 0.7 * s, y + sy * s, 0.12 * s),
                  (x + (0.7 + 0.95 * math.cos(a)) * s,
                   y + (sy + 0.95 * math.sin(a)) * s, 0.08 * s), 0.09 * s,
                  (0.9, 0.6, 0.25), seg=6)
    m.cone(x + 2.7 * s, y, 6.9 * s, 0.55 * s, 1.3 * s, (0.88, 0.3, 0.35),
           seg=12)                                      # crest
    return ["bird with beak, wings, tail feathers, crest and feet"]


def _obj_butterfly(m, x, y, s, color, rng):
    wing = _c(color, (0.55, 0.35, 0.9))
    for sy in (-1, 1):
        m.sphere(x + 0.9 * s, y + sy * 2.9 * s, 3.6 * s, 2.5 * s, 2.5 * s,
                 0.32 * s, wing, seg=24, rings=14)
        m.sphere(x - 1.9 * s, y + sy * 2.3 * s, 3.35 * s, 1.9 * s, 1.95 * s,
                 0.3 * s, _shade(wing, 1.2), seg=22, rings=13)
        for dx, dy, rr in [(1.7, 3.6, 0.62), (0.2, 2.2, 0.45),
                           (-2.3, 2.9, 0.5)]:
            m.sphere(x + dx * s, y + sy * dy * s, 3.95 * s, rr * s, rr * s,
                     0.18 * s, (0.97, 0.85, 0.35), seg=14, rings=9)
            m.sphere(x + dx * s, y + sy * dy * s, 4.02 * s, rr * 0.5 * s,
                     rr * 0.5 * s, 0.2 * s, (0.15, 0.12, 0.25), seg=10,
                     rings=7)
    m.sphere(x, y, 3.55 * s, 3.3 * s, 0.62 * s, 0.62 * s, (0.18, 0.15, 0.25),
             seg=20, rings=12)                          # body
    m.sphere(x + 3.6 * s, y, 3.75 * s, 0.85 * s, 0.8 * s, 0.8 * s,
             (0.18, 0.15, 0.25), seg=16, rings=11)
    for sy in (-1, 1):                                  # antennae
        for i in range(7):
            t = i / 6
            m.sphere(x + (4.1 + 1.5 * t) * s,
                     y + sy * (0.35 + 1.15 * t) * s,
                     (4.35 + 1.5 * t) * s, 0.09 * s, 0.09 * s, 0.09 * s,
                     (0.18, 0.15, 0.25), seg=6, rings=5)
        m.sphere(x + 5.75 * s, y + sy * 1.6 * s, 6.0 * s, 0.3 * s, 0.3 * s,
                 0.3 * s, wing, seg=10, rings=8)
    _flower_stem(m, x - 3.4 * s, y - 3.4 * s, s, rng)
    return ["butterfly with spotted wings, body and antennae over a flower"]


def _flower_stem(m, x, y, s, rng):
    _beam(m, (x, y, 0), (x, y, 2.6 * s), 0.12 * s, (0.25, 0.55, 0.26), seg=7)
    for i in range(7):
        a = 2 * math.pi * i / 7
        m.sphere(x + 0.85 * s * math.cos(a), y + 0.85 * s * math.sin(a),
                 2.85 * s, 0.62 * s, 0.45 * s, 0.26 * s, (0.95, 0.55, 0.7),
                 seg=10, rings=7)
    m.sphere(x, y, 3.0 * s, 0.45 * s, 0.45 * s, 0.36 * s, (0.97, 0.8, 0.25),
             seg=12, rings=9)


def _obj_lion(m, x, y, s, color, rng):
    fur = _c(color, (0.85, 0.62, 0.32))
    m.sphere(x, y, 3.3 * s, 4.2 * s, 2.3 * s, 2.35 * s, fur, seg=28, rings=17)
    m.sphere(x + 4.5 * s, y, 4.9 * s, 2.5 * s, 2.5 * s, 2.5 * s,
             (0.62, 0.4, 0.2), seg=26, rings=17)        # mane
    for i in range(14):
        a = 2 * math.pi * i / 14
        m.sphere(x + 4.5 * s, y + 2.55 * s * math.cos(a),
                 (4.9 + 2.55 * math.sin(a)) * s, 0.85 * s, 0.8 * s, 0.8 * s,
                 _jit(rng, (0.58, 0.36, 0.18), 0.1), seg=11, rings=8)
    m.sphere(x + 5.6 * s, y, 4.9 * s, 1.85 * s, 1.75 * s, 1.75 * s, fur,
             seg=24, rings=16)
    m.sphere(x + 7.1 * s, y, 4.45 * s, 0.95 * s, 1.05 * s, 0.85 * s,
             _shade(fur, 1.18), seg=16, rings=11)       # muzzle
    m.sphere(x + 7.95 * s, y, 4.85 * s, 0.3 * s, 0.42 * s, 0.28 * s,
             (0.45, 0.22, 0.2), seg=10, rings=8)
    for sy in (-0.85, 0.85):
        m.sphere(x + 6.9 * s, y + sy * s, 5.65 * s, 0.26 * s, 0.26 * s,
                 0.26 * s, (0.35, 0.22, 0.1), seg=10, rings=8)
    for dx in (-2.9, 2.7):
        for sy in (-1.55, 1.55):
            _beam(m, (x + dx * s, y + sy * s, 0.3 * s),
                  (x + dx * s, y + sy * s, 2.5 * s), 0.62 * s, fur, seg=12)
            m.sphere(x + dx * s + 0.35 * s, y + sy * s, 0.38 * s, 0.9 * s,
                     0.72 * s, 0.4 * s, _shade(fur, 1.1), seg=12, rings=8)
    for i in range(8):
        t = i / 7
        m.sphere(x + (-4.1 - 1.4 * math.sin(t * 2.2)) * s, y,
                 (4.0 + 3.2 * t) * s, 0.34 * s, 0.34 * s, 0.34 * s, fur,
                 seg=10, rings=8)
    m.sphere(x - 5.4 * s, y, 7.6 * s, 0.62 * s, 0.62 * s, 0.8 * s,
             (0.45, 0.3, 0.16), seg=12, rings=9)
    return ["lion with full mane, muzzle, paws and tufted tail"]


def _obj_monkey(m, x, y, s, color, rng):
    fur = _c(color, (0.55, 0.4, 0.28))
    skin = (0.92, 0.72, 0.58)
    m.sphere(x, y, 3.1 * s, 2.2 * s, 1.9 * s, 2.5 * s, fur, seg=24, rings=16)
    m.sphere(x, y - 1.35 * s, 2.9 * s, 1.6 * s, 0.95 * s, 1.9 * s, skin,
             seg=20, rings=13)                          # belly
    m.sphere(x, y, 6.5 * s, 1.75 * s, 1.65 * s, 1.7 * s, fur, seg=24,
             rings=16)
    m.sphere(x, y - 1.25 * s, 6.25 * s, 1.35 * s, 0.8 * s, 1.3 * s, skin,
             seg=20, rings=13)
    for sx in (-1.8, 1.8):
        m.sphere(x + sx * s, y, 6.7 * s, 0.62 * s, 0.35 * s, 0.62 * s, fur,
                 seg=13, rings=10)
        m.sphere(x + sx * s, y - 0.3 * s, 6.7 * s, 0.4 * s, 0.2 * s, 0.4 * s,
                 skin, seg=11, rings=8)
    for sx in (-0.58, 0.58):
        m.sphere(x + sx * s, y - 1.95 * s, 6.75 * s, 0.2 * s, 0.16 * s,
                 0.2 * s, (0.1, 0.08, 0.07), seg=9, rings=7)
    m.sphere(x, y - 1.95 * s, 5.85 * s, 0.55 * s, 0.35 * s, 0.4 * s, skin,
             seg=12, rings=9)
    for sx in (-1, 1):                                  # arms and legs
        _beam(m, (x + sx * 1.9 * s, y, 4.6 * s),
              (x + sx * 4.3 * s, y - 0.6 * s, 6.6 * s), 0.52 * s, fur, seg=11)
        m.sphere(x + sx * 4.5 * s, y - 0.65 * s, 6.85 * s, 0.62 * s, 0.55 * s,
                 0.62 * s, skin, seg=12, rings=9)
        _beam(m, (x + sx * 1.5 * s, y, 1.6 * s),
              (x + sx * 3.1 * s, y - 1.1 * s, 0.35 * s), 0.62 * s, fur,
              seg=11)
        m.sphere(x + sx * 3.45 * s, y - 1.5 * s, 0.35 * s, 0.95 * s, 0.6 * s,
                 0.35 * s, skin, seg=12, rings=8)
    for i in range(10):                                 # curled tail
        t = i / 9
        m.sphere(x + (2.0 + 2.6 * math.sin(t * 3.6)) * s, y + 1.7 * s,
                 (2.2 + 4.6 * t) * s, 0.3 * s, 0.3 * s, 0.3 * s, fur,
                 seg=9, rings=7)
    _obj_apple(m, x + 4.9 * s, y - 2.6 * s, 0.55 * s, None, rng)
    return ["monkey with ears, face, arms, legs, curled tail and fruit"]


def _obj_turtle(m, x, y, s, color, rng):
    shell = _c(color, (0.3, 0.52, 0.32))
    m.sphere(x, y, 1.55 * s, 4.4 * s, 3.6 * s, 1.95 * s, shell, seg=30,
             rings=18)
    for i in range(7):                                  # shell plates
        a = 2 * math.pi * i / 7
        m.sphere(x + 2.2 * s * math.cos(a), y + 1.75 * s * math.sin(a),
                 3.15 * s, 1.25 * s, 1.05 * s, 0.5 * s,
                 _shade(shell, 0.78 if i % 2 else 1.15), seg=14, rings=10)
    m.sphere(x, y, 3.55 * s, 1.5 * s, 1.3 * s, 0.55 * s, _shade(shell, 1.22),
             seg=16, rings=11)
    m.sphere(x + 5.3 * s, y, 1.9 * s, 1.35 * s, 1.1 * s, 1.05 * s,
             (0.45, 0.68, 0.42), seg=20, rings=14)      # head
    for sy in (-0.72, 0.72):
        m.sphere(x + 6.25 * s, y + sy * s, 2.35 * s, 0.2 * s, 0.2 * s,
                 0.2 * s, (0.08, 0.1, 0.08), seg=9, rings=7)
    for dx in (-3.1, 3.0):
        for sy in (-1, 1):
            m.sphere(x + dx * s, y + sy * 3.9 * s, 0.75 * s, 1.35 * s,
                     1.05 * s, 0.62 * s, (0.45, 0.68, 0.42), seg=16, rings=11)
    _beam(m, (x - 4.3 * s, y, 1.4 * s), (x - 6.0 * s, y, 0.9 * s), 0.4 * s,
          (0.45, 0.68, 0.42), seg=10, r2=0.12 * s)
    return ["turtle with patterned shell, head, flippers and tail"]


def _obj_snake(m, x, y, s, color, rng):
    body = _c(color, (0.3, 0.62, 0.35))
    pts = []
    for i in range(42):
        t = i / 41
        a = t * math.pi * 5.2
        rr = (5.2 - 3.6 * t) * s
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a),
                    (0.65 + 0.55 * t) * s))
    for i, (px, py, pz) in enumerate(pts):
        m.sphere(px, py, pz, 0.72 * s, 0.72 * s, 0.6 * s,
                 _shade(body, 0.82 if i % 4 == 0 else 1.05), seg=13, rings=9)
    hx, hy = x + 0.4 * s, y - 0.6 * s
    for i in range(8):                                  # raised neck
        t = i / 7
        m.sphere(hx + 0.7 * s * math.sin(t * 2), hy - 1.3 * s * t,
                 (1.2 + 4.6 * t) * s, 0.68 * s, 0.68 * s, 0.68 * s, body,
                 seg=13, rings=10)
    m.sphere(hx + 0.55 * s, hy - 1.7 * s, 6.25 * s, 1.35 * s, 0.55 * s,
             1.7 * s, _shade(body, 1.12), seg=18, rings=12)   # hood
    m.sphere(hx + 0.55 * s, hy - 2.15 * s, 6.6 * s, 0.85 * s, 0.8 * s,
             0.75 * s, body, seg=16, rings=11)
    for sx in (-0.42, 0.42):
        m.sphere(hx + (0.55 + sx) * s, hy - 2.85 * s, 6.9 * s, 0.17 * s,
                 0.17 * s, 0.17 * s, (0.08, 0.08, 0.08), seg=8, rings=6)
    for sx in (-0.3, 0.3):                              # forked tongue
        _beam(m, (hx + 0.55 * s, hy - 2.9 * s, 6.35 * s),
              (hx + (0.55 + sx) * s, hy - 4.1 * s, 6.15 * s), 0.07 * s,
              (0.88, 0.2, 0.3), seg=6)
    return ["coiled snake with raised hood, eyes and forked tongue"]


def _obj_egg(m, x, y, s, color, rng):
    m.cylinder(x, y, 0, 3.4 * s, 0.5 * s, (0.72, 0.55, 0.36), seg=26)
    for dx, dy, col in [(-1.7, 0.9, (0.97, 0.94, 0.88)),
                        (1.8, 0.7, (0.9, 0.78, 0.62)),
                        (0.1, -1.9, (0.97, 0.94, 0.88))]:
        m.sphere(x + dx * s, y + dy * s, 2.6 * s, 1.85 * s, 1.85 * s,
                 2.45 * s, _c(color, col), seg=24, rings=16)
    m.sphere(x + 4.6 * s, y - 1.2 * s, 0.75 * s, 2.1 * s, 1.9 * s, 0.55 * s,
             (0.98, 0.96, 0.9), seg=20, rings=12)       # fried egg white
    m.sphere(x + 4.6 * s, y - 1.2 * s, 1.25 * s, 0.95 * s, 0.95 * s, 0.62 * s,
             (0.98, 0.68, 0.15), seg=18, rings=12)      # yolk
    return ["eggs in a nest bowl with a fried egg beside"]


def _obj_candle(m, x, y, s, color, rng):
    wax = _c(color, (0.97, 0.93, 0.85))
    m.cylinder(x, y, 0, 3.2 * s, 0.45 * s, (0.78, 0.62, 0.3), seg=28)
    m.cylinder(x, y, 0.45 * s, 1.85 * s, 6.4 * s, wax, seg=28)
    for i in range(9):                                  # wax drips
        a = 2 * math.pi * i / 9
        dl = rng.uniform(0.7, 2.0)
        m.sphere(x + 1.82 * s * math.cos(a), y + 1.82 * s * math.sin(a),
                 (6.85 - dl / 2) * s, 0.28 * s, 0.28 * s, dl / 2 * s, wax,
                 seg=9, rings=7)
    _beam(m, (x, y, 6.85 * s), (x + 0.12 * s, y, 7.55 * s), 0.07 * s,
          (0.15, 0.12, 0.1), seg=6)
    m.sphere(x + 0.15 * s, y, 8.35 * s, 0.52 * s, 0.52 * s, 1.05 * s,
             (1.0, 0.58, 0.12), seg=16, rings=12)
    m.sphere(x + 0.15 * s, y, 8.15 * s, 0.28 * s, 0.28 * s, 0.62 * s,
             (1.0, 0.88, 0.42), seg=12, rings=9)
    for dx, dy in [(-3.6, 2.2), (3.7, 1.8)]:            # diyas beside
        m.cylinder(x + dx * s, y + dy * s, 0, 1.5 * s, 0.8 * s,
                   (0.66, 0.36, 0.22), seg=20, r2=1.75 * s)
        m.sphere(x + dx * s, y + dy * s, 1.45 * s, 0.3 * s, 0.3 * s, 0.62 * s,
                 (1.0, 0.62, 0.15), seg=12, rings=9)
    return ["lit candle with wax drips, flame, holder and diyas"]


def _obj_key(m, x, y, s, color, rng):
    metal = _c(color, (0.82, 0.66, 0.22))
    for i in range(22):                                 # bow ring
        a = 2 * math.pi * i / 22
        m.sphere(x - 4.2 * s + 1.9 * s * math.cos(a), y,
                 3.4 * s + 1.9 * s * math.sin(a), 0.42 * s, 0.42 * s,
                 0.42 * s, metal, seg=10, rings=8)
    _beam(m, (x - 2.5 * s, y, 3.4 * s), (x + 5.4 * s, y, 3.4 * s), 0.5 * s,
          metal, seg=14)
    m.cylinder(x - 1.6 * s, y, 2.75 * s, 0.85 * s, 1.3 * s, metal, seg=16)
    for dx, hh in [(3.4, 1.7), (4.55, 2.35), (5.4, 1.35)]:   # teeth
        m.box(x + dx * s, y, (3.4 - hh / 2) * s, 0.75 * s, 0.72 * s, hh * s,
              metal)
    return ["golden key with ring bow, shaft, collar and teeth"]


def _obj_sword(m, x, y, s, color, rng, shield=False):
    if shield:
        body = _c(color, (0.62, 0.2, 0.24))
        m.box(x, y, 5.2 * s, 7.6 * s, 0.8 * s, 8.6 * s, body)
        m.cone(x, y, 0.2 * s, 3.8 * s, 1.6 * s, body, seg=4)
        m.box(x, y - 0.5 * s, 5.2 * s, 1.5 * s, 0.3 * s, 8.2 * s,
              (0.9, 0.78, 0.4))
        m.box(x, y - 0.5 * s, 6.6 * s, 7.2 * s, 0.3 * s, 1.5 * s,
              (0.9, 0.78, 0.4))
        m.sphere(x, y - 0.75 * s, 5.2 * s, 1.25 * s, 0.65 * s, 1.25 * s,
                 (0.82, 0.84, 0.87), seg=18, rings=12)
        for i in range(10):
            a = 2 * math.pi * i / 10
            m.sphere(x + 3.35 * s * math.cos(a), y - 0.5 * s,
                     (5.2 + 3.9 * math.sin(a)) * s, 0.26 * s, 0.26 * s,
                     0.26 * s, (0.9, 0.78, 0.4), seg=9, rings=7)
        return ["shield with cross emblem, boss and rivets"]
    steel = _c(color, (0.82, 0.86, 0.9))
    m.box(x, y, 8.2 * s, 1.35 * s, 0.34 * s, 10.6 * s, steel)
    m.box(x, y - 0.2 * s, 8.2 * s, 0.34 * s, 0.14 * s, 10.2 * s,
          _shade(steel, 0.72))                          # fuller
    m.cone(x, y, 13.5 * s, 0.72 * s, 2.2 * s, steel, seg=4)
    m.box(x, y, 2.75 * s, 5.2 * s, 0.85 * s, 0.75 * s, (0.85, 0.66, 0.22))
    for sx in (-2.6, 2.6):
        m.sphere(x + sx * s, y, 2.75 * s, 0.52 * s, 0.52 * s, 0.52 * s,
                 (0.85, 0.66, 0.22), seg=12, rings=9)
    m.cylinder(x, y, 0.55 * s, 0.52 * s, 1.9 * s, (0.4, 0.26, 0.16), seg=14)
    for i in range(4):
        m.cylinder(x, y, (0.8 + i * 0.42) * s, 0.57 * s, 0.16 * s,
                   (0.25, 0.16, 0.1), seg=14)
    m.sphere(x, y, 0.45 * s, 0.72 * s, 0.72 * s, 0.55 * s, (0.85, 0.66, 0.22),
             seg=14, rings=10)
    return ["sword with blade, fuller, guard, wrapped grip and pommel"]


def _obj_bat(m, x, y, s, color, rng):
    wood = _c(color, (0.85, 0.7, 0.48))
    m.box(x, y, 5.4 * s, 2.5 * s, 1.15 * s, 9.4 * s, wood)
    m.box(x, y - 0.62 * s, 5.4 * s, 2.1 * s, 0.14 * s, 8.8 * s,
          _shade(wood, 1.12))
    m.cylinder(x, y, 9.9 * s, 0.62 * s, 3.6 * s, wood, seg=14, r2=0.5 * s)
    m.cylinder(x, y, 10.1 * s, 0.66 * s, 3.1 * s, (0.16, 0.16, 0.2), seg=14)
    m.cylinder(x, y, 13.45 * s, 0.78 * s, 0.4 * s, (0.16, 0.16, 0.2), seg=14)
    m.sphere(x + 3.4 * s, y - 1.6 * s, 1.25 * s, 1.25 * s, 1.25 * s, 1.25 * s,
             (0.85, 0.2, 0.22), seg=20, rings=14)       # cricket ball
    for i in range(12):
        a = 2 * math.pi * i / 12
        m.sphere(x + 3.4 * s + 1.18 * s * math.cos(a), y - 1.6 * s,
                 (1.25 + 1.18 * math.sin(a)) * s, 0.11 * s, 0.11 * s,
                 0.11 * s, (0.97, 0.95, 0.9), seg=6, rings=5)
    for dx in (-3.6, -2.7, -1.8):                       # stumps
        m.cylinder(x + dx * s, y + 1.4 * s, 0, 0.34 * s, 4.6 * s,
                   (0.92, 0.78, 0.45), seg=12)
    return ["cricket bat with grip, red ball with seam and three stumps"]


def _obj_football(m, x, y, s, color, rng):
    m.sphere(x, y, 3.3 * s, 3.3 * s, 3.3 * s, 3.3 * s,
             _c(color, (0.96, 0.96, 0.95)), seg=34, rings=22)
    for i in range(12):
        a = 2 * math.pi * i / 12
        ph = 0.65 + (i % 3) * 0.85
        m.sphere(x + 3.22 * s * math.sin(ph) * math.cos(a),
                 y + 3.22 * s * math.sin(ph) * math.sin(a),
                 (3.3 + 3.22 * math.cos(ph)) * s, 0.78 * s, 0.78 * s,
                 0.5 * s, (0.1, 0.1, 0.13), seg=12, rings=9)
    m.sphere(x, y, 6.62 * s, 0.85 * s, 0.85 * s, 0.42 * s, (0.1, 0.1, 0.13),
             seg=12, rings=9)
    return ["football with black pentagon patches"]


def _obj_racket(m, x, y, s, color, rng):
    frame = _c(color, (0.25, 0.5, 0.85))
    for i in range(30):
        a = 2 * math.pi * i / 30
        m.sphere(x + 3.5 * s * math.cos(a), y, (9.6 + 4.4 * math.sin(a)) * s,
                 0.3 * s, 0.3 * s, 0.3 * s, frame, seg=9, rings=7)
    for i in range(-3, 4):                              # strings
        _beam(m, (x + i * 0.95 * s, y, 5.6 * s), (x + i * 0.95 * s, y,
              13.6 * s), 0.045 * s, (0.92, 0.92, 0.9), seg=5)
        _beam(m, (x - 3.3 * s, y, (9.6 + i * 1.15) * s),
              (x + 3.3 * s, y, (9.6 + i * 1.15) * s), 0.045 * s,
              (0.92, 0.92, 0.9), seg=5)
    _beam(m, (x - 1.15 * s, y, 5.5 * s), (x - 0.4 * s, y, 3.4 * s), 0.22 * s,
          frame, seg=9)
    _beam(m, (x + 1.15 * s, y, 5.5 * s), (x + 0.4 * s, y, 3.4 * s), 0.22 * s,
          frame, seg=9)
    m.cylinder(x, y, 0, 0.52 * s, 3.6 * s, (0.2, 0.16, 0.13), seg=14)
    m.sphere(x + 4.9 * s, y - 1.5 * s, 1.05 * s, 1.05 * s, 1.05 * s, 1.05 * s,
             (0.78, 0.9, 0.3), seg=18, rings=12)        # tennis ball
    return ["racket with oval head, string grid, throat, grip and ball"]


def _obj_brush(m, x, y, s, color, rng):
    handle = _c(color, (0.25, 0.6, 0.9))
    m.box(x, y, 5.2 * s, 1.15 * s, 0.75 * s, 9.2 * s, handle)
    m.sphere(x, y, 0.75 * s, 0.62 * s, 0.42 * s, 0.62 * s, handle, seg=12,
             rings=9)
    m.box(x, y, 10.7 * s, 1.35 * s, 0.9 * s, 2.3 * s, _shade(handle, 1.15))
    for r in range(5):
        for c in range(3):
            m.box(x + (-0.42 + c * 0.42) * s, y - 0.72 * s,
                  (9.95 + r * 0.42) * s, 0.3 * s, 0.55 * s, 0.3 * s,
                  (0.96, 0.97, 0.98))
    m.box(x, y - 1.02 * s, 10.75 * s, 1.15 * s, 0.28 * s, 1.9 * s,
          (0.45, 0.8, 0.95))                            # toothpaste
    m.box(x + 3.2 * s, y - 1.2 * s, 1.5 * s, 1.7 * s, 1.1 * s, 3.0 * s,
          (0.92, 0.94, 0.96))                           # toothpaste tube
    m.box(x + 3.2 * s, y - 1.8 * s, 1.7 * s, 1.35 * s, 0.12 * s, 1.6 * s,
          (0.25, 0.6, 0.9))
    m.cylinder(x + 3.2 * s, y - 1.2 * s, 3.0 * s, 0.55 * s, 0.7 * s,
               (0.85, 0.3, 0.3), seg=14)
    return ["toothbrush with bristles and toothpaste"]


def _obj_soap(m, x, y, s, color, rng):
    body = _c(color, (0.55, 0.82, 0.9))
    m.box(x, y, 0.45 * s, 8.6 * s, 5.6 * s, 0.9 * s, (0.93, 0.94, 0.95))
    m.sphere(x, y, 2.15 * s, 3.7 * s, 2.45 * s, 1.35 * s, body, seg=28,
             rings=16)
    m.sphere(x, y, 3.25 * s, 2.5 * s, 1.5 * s, 0.55 * s, _shade(body, 1.18),
             seg=22, rings=12)
    for i in range(16):                                 # bubbles
        m.sphere(x + rng.uniform(-3.6, 3.6) * s,
                 y + rng.uniform(-2.6, 2.6) * s,
                 rng.uniform(3.4, 5.6) * s, rng.uniform(0.3, 0.75) * s,
                 rng.uniform(0.3, 0.75) * s, rng.uniform(0.3, 0.75) * s,
                 (0.88, 0.95, 0.99), seg=12, rings=9)
    return ["soap bar on a dish with foam bubbles"]


def _obj_toilet(m, x, y, s, color, rng):
    body = _c(color, (0.96, 0.97, 0.98))
    m.box(x, y + 3.4 * s, 5.6 * s, 5.6 * s, 2.2 * s, 5.4 * s, body)
    m.box(x, y + 3.4 * s, 8.5 * s, 5.9 * s, 2.5 * s, 0.5 * s,
          _shade(body, 0.94))
    m.cylinder(x, y + 3.4 * s, 8.75 * s, 0.55 * s, 0.3 * s,
               (0.75, 0.78, 0.82), seg=14)
    m.cylinder(x, y + 0.6 * s, 0, 2.1 * s, 3.4 * s, body, seg=24,
               r2=2.75 * s)
    m.sphere(x, y - 0.9 * s, 3.85 * s, 2.85 * s, 3.5 * s, 1.15 * s, body,
             seg=28, rings=16)                          # bowl
    m.sphere(x, y - 1.0 * s, 4.55 * s, 2.25 * s, 2.85 * s, 0.5 * s,
             (0.55, 0.78, 0.92), seg=24, rings=13)      # water
    for i in range(24):                                 # seat ring
        a = 2 * math.pi * i / 24
        m.sphere(x + 2.65 * s * math.cos(a), y - 0.95 * s + 3.25 * s * math.sin(a),
                 4.85 * s, 0.42 * s, 0.42 * s, 0.3 * s, _shade(body, 0.92),
                 seg=9, rings=7)
    return ["toilet with tank, flush button, bowl, water and seat"]


def _obj_bathtub(m, x, y, s, color, rng):
    body = _c(color, (0.96, 0.97, 0.98))
    m.sphere(x, y, 2.7 * s, 7.6 * s, 3.9 * s, 2.7 * s, body, seg=34, rings=18)
    m.sphere(x, y, 4.35 * s, 6.9 * s, 3.25 * s, 1.35 * s, (0.55, 0.8, 0.94),
             seg=30, rings=15)                          # water
    for i in range(22):                                 # foam
        m.sphere(x + rng.uniform(-6.2, 6.2) * s, y + rng.uniform(-2.7, 2.7) * s,
                 rng.uniform(5.2, 6.1) * s, rng.uniform(0.45, 0.95) * s,
                 rng.uniform(0.45, 0.95) * s, rng.uniform(0.4, 0.8) * s,
                 (0.98, 0.99, 1.0), seg=12, rings=9)
    for sx in (-5.8, 5.8):
        for sy in (-2.6, 2.6):
            _beam(m, (x + sx * s, y + sy * s, 0), (x + sx * s, y + sy * s,
                  1.3 * s), 0.34 * s, (0.78, 0.66, 0.3), seg=10)
    _beam(m, (x + 7.3 * s, y, 4.6 * s), (x + 7.3 * s, y, 8.4 * s), 0.3 * s,
          (0.78, 0.8, 0.84), seg=12)                    # tap pipe
    _beam(m, (x + 7.3 * s, y, 8.4 * s), (x + 5.9 * s, y, 8.4 * s), 0.3 * s,
          (0.78, 0.8, 0.84), seg=12)
    _beam(m, (x + 5.9 * s, y, 8.4 * s), (x + 5.9 * s, y, 7.5 * s), 0.34 * s,
          (0.78, 0.8, 0.84), seg=12)
    m.sphere(x - 3.4 * s, y - 0.8 * s, 6.1 * s, 1.05 * s, 0.85 * s, 0.8 * s,
             (0.98, 0.8, 0.22), seg=16, rings=11)       # rubber duck
    m.sphere(x - 2.55 * s, y - 0.8 * s, 6.95 * s, 0.62 * s, 0.58 * s, 0.58 * s,
             (0.98, 0.8, 0.22), seg=14, rings=10)
    m.sphere(x - 1.95 * s, y - 0.8 * s, 6.8 * s, 0.42 * s, 0.5 * s, 0.3 * s,
             (0.95, 0.52, 0.18), seg=11, rings=8)
    return ["bathtub with water, foam, brass feet, tap and rubber duck"]


def _obj_wardrobe(m, x, y, s, color, rng, shelf=False):
    wood = _c(color, (0.52, 0.36, 0.23))
    m.box(x, y, 6.4 * s, 13 * s, 5.2 * s, 12.8 * s, wood)
    if shelf:
        for r in range(4):
            zz = (2.0 + r * 3.0) * s
            m.box(x, y - 2.72 * s, zz, 12.2 * s, 0.35 * s, 0.4 * s,
                  _shade(wood, 1.18))
            bx = -5.6
            while bx < 5.2:
                bw = rng.uniform(0.55, 1.0)
                m.box(x + bx * s, y - 2.45 * s, zz + 1.15 * s, bw * s,
                      1.7 * s, 2.3 * s,
                      rng.choice([(0.8, 0.3, 0.28), (0.28, 0.5, 0.82),
                                  (0.35, 0.72, 0.4), (0.95, 0.78, 0.3),
                                  (0.6, 0.4, 0.85)]))
                bx += bw + 0.14
        return ["bookshelf with four shelves of colourful books"]
    for sx in (-3.25, 3.25):
        m.box(x + sx * s, y - 2.68 * s, 6.4 * s, 5.9 * s, 0.22 * s, 11.6 * s,
              _shade(wood, 1.12))
        m.box(x + sx * s, y - 2.84 * s, 8.6 * s, 4.6 * s, 0.14 * s, 6.2 * s,
              _shade(wood, 0.88))
        m.box(x + sx * s, y - 2.84 * s, 3.1 * s, 4.6 * s, 0.14 * s, 3.6 * s,
              _shade(wood, 0.88))
        _beam(m, (x + (sx - 2.55 if sx > 0 else sx + 2.55) * s, y - 3.05 * s,
                  5.3 * s),
              (x + (sx - 2.55 if sx > 0 else sx + 2.55) * s, y - 3.05 * s,
               7.5 * s), 0.16 * s, (0.85, 0.68, 0.3), seg=9)
    m.box(x, y, 13.05 * s, 13.7 * s, 5.8 * s, 0.55 * s, _shade(wood, 0.82))
    return ["wardrobe with two panelled doors and brass handles"]


def _obj_oven(m, x, y, s, color, rng):
    body = _c(color, (0.78, 0.8, 0.84))
    m.box(x, y, 4.4 * s, 9.6 * s, 8.2 * s, 8.8 * s, body)
    m.box(x, y - 4.18 * s, 4.0 * s, 7.8 * s, 0.18 * s, 5.6 * s,
          (0.12, 0.13, 0.17))                           # oven window
    m.box(x, y - 4.3 * s, 4.0 * s, 6.6 * s, 0.1 * s, 4.4 * s,
          (0.95, 0.55, 0.2))                            # glow inside
    _beam(m, (x - 4.1 * s, y - 4.55 * s, 7.45 * s),
          (x + 4.1 * s, y - 4.55 * s, 7.45 * s), 0.22 * s, (0.55, 0.57, 0.6),
          seg=10)
    for i in range(5):
        m.cylinder(x + (-3.6 + i * 1.8) * s, y - 4.25 * s, 8.15 * s, 0.5 * s,
                   0.4 * s, (0.2, 0.2, 0.24), seg=14)
    for dx in (-2.5, 2.5):
        for dy in (-2.1, 2.1):
            m.cylinder(x + dx * s, y + dy * s, 8.82 * s, 1.55 * s, 0.22 * s,
                       (0.16, 0.16, 0.18), seg=22)
    m.cylinder(x - 2.5 * s, y - 2.1 * s, 9.05 * s, 1.75 * s, 1.5 * s,
               (0.72, 0.74, 0.78), seg=24)              # pot
    m.cylinder(x - 2.5 * s, y - 2.1 * s, 10.5 * s, 1.85 * s, 0.35 * s,
               (0.6, 0.62, 0.66), seg=24)
    m.sphere(x - 2.5 * s, y - 2.1 * s, 11.05 * s, 0.42 * s, 0.42 * s, 0.36 * s,
             (0.2, 0.2, 0.22), seg=12, rings=9)
    return ["oven and stove with glowing window, knobs, burners and pot"]


def _obj_washing(m, x, y, s, color, rng):
    body = _c(color, (0.93, 0.94, 0.96))
    m.box(x, y, 4.9 * s, 9.2 * s, 8.4 * s, 9.8 * s, body)
    m.box(x, y - 4.28 * s, 8.85 * s, 9.2 * s, 0.16 * s, 1.7 * s,
          _shade(body, 0.9))
    m.cylinder(x + 3.1 * s, y - 4.45 * s, 8.85 * s, 0.85 * s, 0.45 * s,
               (0.3, 0.32, 0.36), seg=18)
    for i in range(4):
        m.sphere(x + (-3.6 + i * 1.15) * s, y - 4.42 * s, 8.85 * s, 0.3 * s,
                 0.18 * s, 0.3 * s, (0.35, 0.7, 0.9), seg=10, rings=8)
    for i in range(26):                                 # door ring
        a = 2 * math.pi * i / 26
        m.sphere(x + 3.15 * s * math.cos(a), y - 4.35 * s,
                 (4.6 + 3.15 * math.sin(a)) * s, 0.5 * s, 0.42 * s, 0.5 * s,
                 (0.62, 0.65, 0.7), seg=10, rings=8)
    m.sphere(x, y - 4.15 * s, 4.6 * s, 2.95 * s, 0.75 * s, 2.95 * s,
             (0.35, 0.6, 0.82), seg=28, rings=16)       # glass with water
    for i in range(12):
        m.sphere(x + rng.uniform(-2.2, 2.2) * s, y - 4.75 * s,
                 (4.6 + rng.uniform(-2.2, 2.2)) * s, rng.uniform(0.35, 0.8) * s,
                 0.3 * s, rng.uniform(0.35, 0.8) * s, (0.95, 0.98, 1.0),
                 seg=10, rings=8)
    return ["front load washing machine with round door, dial and foam"]


def _obj_ac(m, x, y, s, color, rng):
    body = _c(color, (0.94, 0.95, 0.97))
    m.box(x, y, 6.4 * s, 15 * s, 4.6 * s, 5.2 * s, body)
    m.box(x, y - 2.38 * s, 5.1 * s, 13.6 * s, 0.18 * s, 1.5 * s,
          _shade(body, 0.88))
    for i in range(6):
        m.box(x, y - 2.52 * s, (4.55 + i * 0.24) * s, 13.2 * s, 0.1 * s,
              0.13 * s, (0.55, 0.6, 0.66))
    m.box(x + 5.6 * s, y - 2.4 * s, 7.9 * s, 2.4 * s, 0.14 * s, 1.1 * s,
          (0.12, 0.2, 0.3))
    m.box(x + 5.6 * s, y - 2.5 * s, 7.9 * s, 1.7 * s, 0.08 * s, 0.6 * s,
          (0.4, 0.9, 0.95))                             # temperature display
    for i in range(9):                                  # cool air streams
        for j in range(4):
            t = j / 3
            m.sphere(x + (-6 + i * 1.5) * s, y - (3.2 + 1.5 * t) * s,
                     (4.4 - 2.6 * t) * s, (0.34 + 0.3 * t) * s,
                     (0.34 + 0.3 * t) * s, (0.3 + 0.25 * t) * s,
                     (0.78, 0.9, 0.98), seg=9, rings=7)
    return ["split air conditioner with vents, display and cool air flow"]


def _obj_bulb(m, x, y, s, color, rng):
    _beam(m, (x, y, 13.5 * s), (x, y, 9.4 * s), 0.13 * s, (0.2, 0.2, 0.22),
          seg=8)
    m.cylinder(x, y, 8.2 * s, 1.05 * s, 1.3 * s, (0.72, 0.74, 0.78), seg=18)
    for i in range(3):
        m.cylinder(x, y, (8.35 + i * 0.38) * s, 1.12 * s, 0.16 * s,
                   (0.58, 0.6, 0.64), seg=18)
    glow = _c(color, (1.0, 0.85, 0.45))
    m.sphere(x, y, 5.4 * s, 2.9 * s, 2.9 * s, 3.3 * s, glow, seg=30, rings=20)
    m.sphere(x - 1.0 * s, y - 2.15 * s, 6.6 * s, 0.75 * s, 0.45 * s, 1.2 * s,
             (1.0, 0.97, 0.85), seg=12, rings=9)
    for i in range(7):                                  # filament
        t = i / 6
        m.sphere(x + (-0.85 + 1.7 * t) * s, y,
                 (5.5 + 0.55 * math.sin(t * math.pi * 4)) * s, 0.14 * s,
                 0.14 * s, 0.14 * s, (1.0, 0.55, 0.12), seg=7, rings=5)
    return ["glowing hanging bulb with screw base, cord and filament"]


def _obj_tent(m, x, y, s, color, rng):
    body = _c(color, (0.9, 0.52, 0.2))
    left_top, right_top = (x, y - 6.5 * s, 7.6 * s), (x, y + 6.5 * s, 7.6 * s)
    _quad(m, [(x - 8.5 * s, y - 6.5 * s, 0), left_top, right_top,
              (x - 8.5 * s, y + 6.5 * s, 0)], body, double=True)
    _quad(m, [(x + 8.5 * s, y + 6.5 * s, 0), right_top, left_top,
              (x + 8.5 * s, y - 6.5 * s, 0)], _shade(body, 0.88), double=True)
    _quad(m, [(x - 8.5 * s, y - 6.5 * s, 0), (x + 8.5 * s, y - 6.5 * s, 0),
              left_top], _shade(body, 1.12), double=True)
    _quad(m, [(x + 8.5 * s, y + 6.5 * s, 0), (x - 8.5 * s, y + 6.5 * s, 0),
              right_top], _shade(body, 0.78), double=True)
    _quad(m, [(x - 2.6 * s, y - 6.62 * s, 0), (x + 2.6 * s, y - 6.62 * s, 0),
              (x, y - 6.62 * s, 5.4 * s)], (0.16, 0.14, 0.13), double=True)
    _beam(m, left_top, right_top, 0.22 * s, (0.45, 0.32, 0.2), seg=9)
    for sx in (-8.5, 8.5):
        for sy in (-6.5, 6.5):
            _beam(m, (x + sx * s, y + sy * s, 1.6 * s),
                  (x + sx * 1.45 * s, y + sy * 1.35 * s, 0), 0.07 * s,
                  (0.9, 0.88, 0.8), seg=6)
            m.cone(x + sx * 1.45 * s, y + sy * 1.35 * s, 0, 0.3 * s, 0.8 * s,
                   (0.6, 0.62, 0.66), seg=9)
    _obj_candle(m, x + 6.8 * s, y - 9.6 * s, 0.42 * s, None, rng)
    return ["camping tent with sloped walls, door, ridge pole, guy ropes "
            "and lantern light"]


def _obj_swing(m, x, y, s, color, rng, slide=False):
    frame = _c(color, (0.25, 0.55, 0.8))
    if slide:
        for sx in (-2.6, 2.6):
            _beam(m, (x + sx * s, y + 7.5 * s, 0), (x + sx * s, y + 7.5 * s,
                  9.6 * s), 0.3 * s, frame, seg=10)
            _beam(m, (x + sx * s, y + 7.5 * s, 9.6 * s),
                  (x + sx * s, y - 8.6 * s, 1.15 * s), 0.3 * s,
                  (0.95, 0.62, 0.18), seg=10)
        for i in range(9):                              # chute segments
            t = i / 8
            m.box(x, y + (7.2 - 15.4 * t) * s, (9.25 - 7.9 * t) * s, 4.7 * s,
                  2.15 * s, 0.42 * s, (0.97, 0.68, 0.2))
        for i in range(6):                              # ladder rungs
            _beam(m, (x - 2.6 * s, y + 8.6 * s, (1.4 + i * 1.45) * s),
                  (x + 2.6 * s, y + 8.6 * s, (1.4 + i * 1.45) * s), 0.18 * s,
                  (0.7, 0.72, 0.76), seg=8)
        m.box(x, y + 7.5 * s, 9.85 * s, 6.2 * s, 3.4 * s, 0.45 * s, frame)
        return ["playground slide with ladder, platform and chute"]
    for sx in (-8.2, 8.2):
        for sy in (-2.8, 2.8):
            _beam(m, (x + sx * s, y + sy * s, 0), (x + sx * 0.82 * s, y,
                  10.6 * s), 0.3 * s, frame, seg=10)
    _beam(m, (x - 7.4 * s, y, 10.6 * s), (x + 7.4 * s, y, 10.6 * s), 0.32 * s,
          frame, seg=12)
    for cx, seat_col in [(-4.2, (0.9, 0.35, 0.3)), (2.8, (0.35, 0.75, 0.45))]:
        for sx in (-1.55, 1.55):
            for i in range(9):
                t = i / 8
                m.sphere(x + (cx + sx) * s, y + 0.55 * s * math.sin(t * 2.4),
                         (10.45 - 7.3 * t) * s, 0.13 * s, 0.13 * s, 0.13 * s,
                         (0.65, 0.67, 0.7), seg=7, rings=5)
        m.box(x + cx * s, y, 2.95 * s, 3.9 * s, 1.75 * s, 0.42 * s, seat_col)
    return ["swing set with A frame, top bar, chains and two seats"]


def _obj_wheelchair(m, x, y, s, color, rng):
    frame = _c(color, (0.3, 0.5, 0.8))
    for sy in (-2.9, 2.9):
        _wheel(m, x - 1.6 * s, y + sy * s, 3.6 * s, 3.6, s,
               tyre=(0.16, 0.16, 0.18), spokes=12)
        _wheel(m, x + 4.3 * s, y + sy * 0.82 * s, 1.05 * s, 1.05, s,
               spokes=6)
        _beam(m, (x - 2.9 * s, y + sy * 0.82 * s, 5.2 * s),
              (x + 3.4 * s, y + sy * 0.82 * s, 5.2 * s), 0.2 * s, frame,
              seg=9)
        _beam(m, (x - 2.9 * s, y + sy * 0.82 * s, 5.2 * s),
              (x - 3.3 * s, y + sy * 0.82 * s, 9.6 * s), 0.2 * s, frame,
              seg=9)
        _beam(m, (x + 3.4 * s, y + sy * 0.82 * s, 5.2 * s),
              (x + 4.3 * s, y + sy * 0.82 * s, 1.2 * s), 0.18 * s, frame,
              seg=9)
        m.box(x + 4.9 * s, y + sy * 0.82 * s, 1.55 * s, 2.3 * s, 1.15 * s,
              0.28 * s, (0.18, 0.18, 0.2))              # footrest
    m.box(x + 0.2 * s, y, 5.55 * s, 6.4 * s, 5.3 * s, 0.65 * s,
          (0.16, 0.18, 0.24))                           # seat
    m.box(x - 3.25 * s, y, 7.7 * s, 0.65 * s, 5.3 * s, 4.6 * s,
          (0.16, 0.18, 0.24))                           # backrest
    for sy in (-2.45, 2.45):
        m.box(x + 0.4 * s, y + sy * s, 7.35 * s, 5.2 * s, 0.85 * s, 0.45 * s,
              frame)                                    # armrests
    return ["wheelchair with big spoked wheels, seat, backrest, armrests "
            "and footrests"]


def _obj_medical(m, x, y, s, color, rng, kind="stethoscope"):
    if kind == "syringe":
        m.cylinder(x, y, 3.4 * s, 1.55 * s, 7.6 * s, (0.9, 0.95, 0.98), seg=24)
        m.cylinder(x, y, 3.4 * s, 1.32 * s, 4.6 * s, (0.55, 0.8, 0.95), seg=22)
        for i in range(6):
            m.cylinder(x, y, (4.2 + i * 1.1) * s, 1.6 * s, 0.16 * s,
                       (0.4, 0.45, 0.5), seg=24)
        m.box(x, y, 11.25 * s, 4.6 * s, 2.2 * s, 0.55 * s, (0.85, 0.88, 0.9))
        m.cylinder(x, y, 11.5 * s, 0.5 * s, 2.2 * s, (0.75, 0.78, 0.82),
                   seg=14)
        m.cylinder(x, y, 13.7 * s, 1.7 * s, 0.55 * s, (0.3, 0.6, 0.9), seg=20)
        m.cone(x, y, 0.1 * s, 0.55 * s, 3.3 * s, (0.78, 0.8, 0.84), seg=14)
        _beam(m, (x, y, 0.15 * s), (x, y, -0.0 * s), 0.05 * s,
              (0.7, 0.72, 0.76), seg=6)
        return ["syringe with barrel, measurements, plunger and needle"]
    tube = _c(color, (0.18, 0.2, 0.28))
    for i in range(25):                                 # U tube
        a = math.pi * i / 24
        m.sphere(x + 4.3 * s * math.cos(a), y, (2.2 + 4.6 * math.sin(a)) * s,
                 0.42 * s, 0.42 * s, 0.42 * s, tube, seg=11, rings=8)
    for sx in (-4.3, 4.3):
        _beam(m, (x + sx * s, y, 2.2 * s), (x + sx * s, y, 9.2 * s), 0.34 * s,
              (0.72, 0.74, 0.78), seg=10)
        m.sphere(x + sx * s, y, 9.65 * s, 0.62 * s, 0.62 * s, 0.62 * s,
                 (0.16, 0.16, 0.2), seg=12, rings=9)    # earpieces
    _beam(m, (x, y, 6.8 * s), (x + 3.4 * s, y - 2.6 * s, 3.4 * s), 0.4 * s,
          tube, seg=11)
    m.cylinder(x + 3.9 * s, y - 3.1 * s, 2.15 * s, 1.65 * s, 0.85 * s,
               (0.78, 0.8, 0.84), seg=26)               # chest piece
    m.cylinder(x + 3.9 * s, y - 3.1 * s, 2.95 * s, 1.35 * s, 0.22 * s,
               (0.92, 0.94, 0.96), seg=26)
    return ["stethoscope with earpieces, tube and chest piece"]


def _obj_scope(m, x, y, s, color, rng, telescope=False):
    body = _c(color, (0.16, 0.17, 0.22))
    if telescope:
        for a in (0.5, 2.6, 4.7):
            _beam(m, (x, y, 5.2 * s),
                  (x + 4.6 * s * math.cos(a), y + 4.6 * s * math.sin(a), 0),
                  0.3 * s, (0.45, 0.47, 0.5), seg=10)
        _beam(m, (x - 4.6 * s, y, 6.2 * s), (x + 5.2 * s, y, 10.6 * s),
              1.35 * s, body, seg=22, r2=1.7 * s)       # main tube
        _beam(m, (x + 5.2 * s, y, 10.6 * s), (x + 6.4 * s, y, 11.15 * s),
              1.78 * s, (0.55, 0.75, 0.92), seg=22, r2=1.78 * s)
        _beam(m, (x - 4.6 * s, y, 6.2 * s), (x - 6.2 * s, y, 5.5 * s),
              0.55 * s, (0.72, 0.74, 0.78), seg=14)     # eyepiece
        _beam(m, (x - 1.5 * s, y + 1.9 * s, 9.2 * s),
              (x + 3.6 * s, y + 1.9 * s, 11.5 * s), 0.5 * s,
              _shade(body, 1.5), seg=14)                # finder scope
        for i in range(14):                             # stars
            m.sphere(x + rng.uniform(6, 11) * s, y + rng.uniform(-5, 5) * s,
                     rng.uniform(9, 15) * s, 0.22 * s, 0.22 * s, 0.22 * s,
                     (1.0, 0.95, 0.75), seg=7, rings=5)
        return ["telescope on tripod with finder scope, eyepiece and stars"]
    m.box(x, y, 0.55 * s, 6.6 * s, 5.2 * s, 1.1 * s, body)
    m.box(x, y - 0.4 * s, 2.6 * s, 5.2 * s, 4.4 * s, 0.55 * s,
          (0.55, 0.57, 0.6))                            # stage
    m.box(x, y - 0.4 * s, 2.98 * s, 3.2 * s, 1.7 * s, 0.14 * s,
          (0.88, 0.94, 0.97))                           # slide
    m.sphere(x, y - 0.4 * s, 3.12 * s, 0.55 * s, 0.55 * s, 0.16 * s,
             (0.85, 0.35, 0.45), seg=12, rings=8)
    _beam(m, (x, y + 2.1 * s, 1.0 * s), (x, y + 2.1 * s, 9.8 * s), 0.65 * s,
          body, seg=14)                                 # pillar
    _beam(m, (x, y + 1.7 * s, 6.4 * s), (x, y - 0.4 * s, 4.1 * s), 1.05 * s,
          body, seg=18, r2=0.8 * s)                     # objective tube
    _beam(m, (x, y + 1.7 * s, 6.4 * s), (x, y + 3.1 * s, 10.6 * s), 0.85 * s,
          body, seg=18, r2=0.7 * s)                     # eyepiece tube
    m.sphere(x, y + 3.35 * s, 11.15 * s, 0.72 * s, 0.72 * s, 0.72 * s,
             (0.35, 0.65, 0.9), seg=14, rings=10)
    for sx in (-1, 1):
        m.cylinder(x + sx * 2.6 * s, y + 2.1 * s, 4.6 * s, 0.85 * s, 0.6 * s,
                   (0.72, 0.74, 0.78), seg=16)          # focus knobs
    m.sphere(x, y - 0.4 * s, 1.55 * s, 0.9 * s, 0.9 * s, 0.45 * s,
             (1.0, 0.9, 0.6), seg=14, rings=10)         # light
    return ["microscope with stage, slide, objective, eyepiece and knobs"]


def _obj_satellite(m, x, y, s, color, rng):
    body = _c(color, (0.82, 0.72, 0.42))
    m.box(x, y, 6.4 * s, 5.4 * s, 5.4 * s, 6.4 * s, body)
    m.box(x, y - 2.78 * s, 6.4 * s, 4.2 * s, 0.16 * s, 4.8 * s,
          (0.62, 0.5, 0.28))
    for sx in (-1, 1):                                  # solar wings
        _beam(m, (x + sx * 2.7 * s, y, 6.4 * s), (x + sx * 4.6 * s, y, 6.4 * s),
              0.3 * s, (0.6, 0.62, 0.66), seg=10)
        for i in range(3):
            px = x + sx * (6.6 + i * 4.15) * s
            m.box(px, y, 6.4 * s, 3.9 * s, 0.28 * s, 6.8 * s,
                  (0.14, 0.3, 0.62))
            for gx in (-1.25, 0, 1.25):
                m.box(px + gx * s, y - 0.2 * s, 6.4 * s, 0.14 * s, 0.1 * s,
                      6.5 * s, (0.45, 0.68, 0.92))
            for gz in (-2.2, 0, 2.2):
                m.box(px, y - 0.2 * s, (6.4 + gz) * s, 3.7 * s, 0.1 * s,
                      0.14 * s, (0.45, 0.68, 0.92))
    m.sphere(x, y, 10.6 * s, 2.3 * s, 2.3 * s, 1.15 * s, (0.92, 0.93, 0.95),
             seg=24, rings=14)                          # dish
    _beam(m, (x, y, 10.9 * s), (x, y, 12.6 * s), 0.14 * s, (0.5, 0.52, 0.56),
          seg=8)
    m.sphere(x, y, 12.85 * s, 0.42 * s, 0.42 * s, 0.42 * s, (0.9, 0.35, 0.3),
             seg=12, rings=9)
    for i in range(16):
        m.sphere(x + rng.uniform(-11, 11) * s, y + rng.uniform(-6, 6) * s,
                 rng.uniform(1, 14) * s, 0.2 * s, 0.2 * s, 0.2 * s,
                 (1.0, 0.96, 0.8), seg=7, rings=5)
    return ["satellite with solar panel wings, dish, antenna and stars"]


def _obj_submarine(m, x, y, s, color, rng):
    body = _c(color, (0.24, 0.3, 0.36))
    m.sphere(x, y, 4.6 * s, 13.5 * s, 3.3 * s, 3.3 * s, body, seg=36,
             rings=20)
    m.box(x + 2.2 * s, y, 8.6 * s, 6.4 * s, 3.1 * s, 3.4 * s, body)  # sail
    for sx in (-1.9, 0, 1.9):
        m.box(x + (2.2 + sx) * s, y - 1.62 * s, 9.3 * s, 1.15 * s, 0.14 * s,
              0.95 * s, (0.65, 0.85, 0.95))
    _beam(m, (x + 3.6 * s, y, 10.3 * s), (x + 3.6 * s, y, 13.2 * s), 0.34 * s,
          _shade(body, 1.25), seg=11)                   # periscope
    _beam(m, (x + 3.6 * s, y, 13.2 * s), (x + 5.0 * s, y, 13.2 * s), 0.34 * s,
          _shade(body, 1.25), seg=11)
    for sy in (-1, 1):                                  # dive planes
        m.box(x + 8.6 * s, y + sy * 4.4 * s, 4.6 * s, 3.6 * s, 3.2 * s,
              0.42 * s, _shade(body, 0.85))
        m.box(x - 12.6 * s, y + sy * 3.3 * s, 4.6 * s, 3.0 * s, 3.4 * s,
              0.42 * s, _shade(body, 0.85))
    m.box(x - 12.6 * s, y, 7.6 * s, 3.0 * s, 0.42 * s, 3.6 * s,
          _shade(body, 0.85))
    for i in range(7):                                  # propeller
        a = 2 * math.pi * i / 7
        m.sphere(x - 14.1 * s, y + 2.3 * s * math.cos(a),
                 (4.6 + 2.3 * math.sin(a)) * s, 0.42 * s, 1.05 * s, 0.62 * s,
                 (0.78, 0.66, 0.3), seg=11, rings=8)
    for i in range(9):                                  # portholes
        m.sphere(x + (-7 + i * 1.9) * s, y - 3.22 * s, 5.3 * s, 0.42 * s,
                 0.2 * s, 0.42 * s, (0.98, 0.88, 0.55), seg=11, rings=8)
    for i in range(14):
        m.sphere(x + rng.uniform(-13, 13) * s, y + rng.uniform(-5, 5) * s,
                 rng.uniform(8.5, 13.5) * s, rng.uniform(0.28, 0.7) * s,
                 rng.uniform(0.28, 0.7) * s, rng.uniform(0.28, 0.7) * s,
                 (0.78, 0.92, 0.98), seg=10, rings=8)
    return ["submarine with sail, periscope, dive planes, propeller and "
            "bubbles"]


def _obj_tank(m, x, y, s, color, rng):
    body = _c(color, (0.36, 0.44, 0.3))
    for sy in (-3.9, 3.9):                              # tracks
        m.box(x, y + sy * s, 1.85 * s, 17.5 * s, 2.9 * s, 3.7 * s,
              (0.16, 0.17, 0.16))
        for i in range(6):
            m.cylinder(x + (-6.8 + i * 2.72) * s, y + sy * 1.02 * s, 1.15 * s,
                       1.28 * s, 0.3 * s, (0.42, 0.46, 0.4), seg=18)
        for i in range(14):
            m.box(x + (-8.1 + i * 1.25) * s, y + sy * s, 3.85 * s, 0.95 * s,
                  3.0 * s, 0.35 * s, (0.24, 0.26, 0.24))
    m.box(x, y, 4.9 * s, 15.5 * s, 8.6 * s, 2.6 * s, body)
    m.sphere(x - 1.2 * s, y, 7.6 * s, 5.6 * s, 4.1 * s, 2.3 * s, body,
             seg=28, rings=16)                          # turret
    _beam(m, (x + 3.6 * s, y, 8.1 * s), (x + 14.6 * s, y, 8.85 * s), 0.62 * s,
          _shade(body, 0.85), seg=16, r2=0.5 * s)       # cannon
    m.cylinder(x + 12.9 * s, y, 8.35 * s, 0.85 * s, 1.5 * s,
               _shade(body, 0.75), seg=16)
    m.cylinder(x - 3.4 * s, y - 1.4 * s, 9.75 * s, 1.25 * s, 0.5 * s,
               _shade(body, 0.8), seg=18)               # hatch
    _beam(m, (x - 5.4 * s, y + 2.6 * s, 8.8 * s),
          (x - 7.6 * s, y + 3.6 * s, 14.5 * s), 0.09 * s, (0.15, 0.15, 0.15),
          seg=6)                                        # antenna
    for i in range(8):
        m.box(x + rng.uniform(-7, 7) * s, y + rng.choice([-4.45, 4.45]) * s,
              rng.uniform(4.2, 6.0) * s, rng.uniform(1.4, 2.8) * s, 0.16 * s,
              rng.uniform(0.9, 1.7) * s, _jit(rng, body, 0.16))
    return ["army tank with tracks, road wheels, turret, cannon and antenna"]


def _obj_tractor(m, x, y, s, color, rng):
    body = _c(color, (0.82, 0.24, 0.2))
    _wheel(m, x - 4.6 * s, y - 3.3 * s, 3.7 * s, 3.7, s, spokes=8)
    _wheel(m, x - 4.6 * s, y + 3.3 * s, 3.7 * s, 3.7, s, spokes=8)
    _wheel(m, x + 5.6 * s, y - 2.9 * s, 2.25 * s, 2.25, s, spokes=8)
    _wheel(m, x + 5.6 * s, y + 2.9 * s, 2.25 * s, 2.25, s, spokes=8)
    m.box(x + 3.2 * s, y, 5.5 * s, 7.6 * s, 4.4 * s, 3.2 * s, body)  # bonnet
    m.box(x + 7.15 * s, y, 5.4 * s, 0.5 * s, 3.9 * s, 3.0 * s,
          (0.2, 0.2, 0.22))                             # grille
    for sy in (-1.45, 1.45):
        m.sphere(x + 7.45 * s, y + sy * s, 6.5 * s, 0.55 * s, 0.55 * s,
                 0.55 * s, (0.98, 0.92, 0.7), seg=12, rings=9)
    m.box(x - 3.1 * s, y, 8.6 * s, 6.2 * s, 5.6 * s, 5.6 * s, body)  # cab
    m.box(x - 3.1 * s, y, 9.3 * s, 6.35 * s, 5.75 * s, 3.4 * s,
          (0.62, 0.82, 0.92))                           # cab glass
    m.box(x - 3.1 * s, y, 11.65 * s, 6.9 * s, 6.3 * s, 0.6 * s,
          _shade(body, 0.85))
    _beam(m, (x + 5.9 * s, y - 1.7 * s, 7.0 * s),
          (x + 5.9 * s, y - 1.7 * s, 10.8 * s), 0.34 * s, (0.25, 0.25, 0.28),
          seg=12)                                       # exhaust stack
    for i in range(5):
        m.sphere(x + 5.9 * s + rng.uniform(-0.4, 0.7) * s, y - 1.7 * s,
                 (11.3 + i * 0.85) * s, (0.42 + i * 0.16) * s,
                 (0.42 + i * 0.16) * s, (0.42 + i * 0.16) * s,
                 (0.82, 0.84, 0.86), seg=10, rings=8)
    for sy in (-3.3, 3.3):                              # rear mudguards
        m.sphere(x - 4.6 * s, y + sy * s, 7.35 * s, 3.9 * s, 1.5 * s, 0.8 * s,
                 body, seg=20, rings=11)
    return ["tractor with big rear wheels, bonnet, glass cab and exhaust"]


def _obj_cart(m, x, y, s, color, rng):
    wood = _c(color, (0.62, 0.45, 0.28))
    m.box(x, y, 4.6 * s, 11.5 * s, 7.2 * s, 0.7 * s, wood)
    for sy in (-3.45, 3.45):
        m.box(x, y + sy * s, 5.9 * s, 11.5 * s, 0.45 * s, 2.2 * s,
              _shade(wood, 0.88))
    for sx in (-5.55, 5.55):
        m.box(x + sx * s, y, 5.9 * s, 0.45 * s, 7.2 * s, 2.2 * s,
              _shade(wood, 0.88))
    for i in range(7):
        m.box(x + (-4.8 + i * 1.6) * s, y, 5.02 * s, 0.24 * s, 6.9 * s,
              0.18 * s, _shade(wood, 0.72))
    for sy in (-3.95, 3.95):
        _wheel(m, x - 0.6 * s, y + sy * s, 3.3 * s, 3.3, s,
               tyre=(0.42, 0.3, 0.2), spokes=12)
    _beam(m, (x - 0.6 * s, y - 4.0 * s, 3.3 * s),
          (x - 0.6 * s, y + 4.0 * s, 3.3 * s), 0.34 * s, (0.45, 0.32, 0.2),
          seg=11)
    for sy in (-1.9, 1.9):                              # shafts
        _beam(m, (x + 5.4 * s, y + sy * s, 4.4 * s),
              (x + 12.6 * s, y + sy * s, 3.4 * s), 0.28 * s, wood, seg=10)
    _beam(m, (x + 12.6 * s, y - 2.5 * s, 3.4 * s),
          (x + 12.6 * s, y + 2.5 * s, 3.4 * s), 0.3 * s, wood, seg=10)
    for i in range(9):                                  # hay load
        m.sphere(x + rng.uniform(-4.4, 4.4) * s, y + rng.uniform(-2.7, 2.7) * s,
                 rng.uniform(6.6, 8.4) * s, rng.uniform(1.3, 2.2) * s,
                 rng.uniform(1.1, 1.9) * s, rng.uniform(0.9, 1.5) * s,
                 _jit(rng, (0.88, 0.74, 0.38), 0.1), seg=14, rings=10)
    return ["wooden cart with spoked wheels, rails, shafts and hay load"]


EVERYDAY_BUILDERS = {
    "cake": _obj_cake, "pizza": _obj_pizza, "burger": _obj_burger,
    "icecream": _obj_icecream, "cup": _obj_cup, "bottle": _obj_bottle,
    "apple": _obj_apple, "flower": _obj_flower, "laptop": _obj_laptop,
    "phone": _obj_phone, "camera": _obj_camera, "watch": _obj_watch,
    "book": _obj_book, "tv": _obj_tv, "fridge": _obj_fridge,
    "fan": _obj_fan, "guitar": _obj_guitar, "piano": _obj_piano,
    "bicycle": _obj_bicycle, "motorcycle": _obj_motorcycle,
    "shoe": _obj_shoe, "hat": _obj_hat, "bag": _obj_bag,
    "umbrella": _obj_umbrella, "gift": _obj_gift, "balloon": _obj_balloon,
    "kite": _obj_kite, "trophy": _obj_trophy, "crown": _obj_crown,
    "diamond": _obj_diamond, "snowman": _obj_snowman, "cat": _obj_cat,
    "fish": _obj_fish, "bird": _obj_bird, "butterfly": _obj_butterfly,
    "lion": _obj_lion, "monkey": _obj_monkey, "turtle": _obj_turtle,
    "snake": _obj_snake, "egg": _obj_egg, "candle": _obj_candle,
    "key": _obj_key, "sword": _obj_sword, "cricket_bat": _obj_bat,
    "football": _obj_football, "tennis": _obj_racket,
    "toothbrush": _obj_brush, "soap": _obj_soap, "toilet": _obj_toilet,
    "bathtub": _obj_bathtub, "oven": _obj_oven,
    "washing_machine": _obj_washing, "air_conditioner": _obj_ac,
    "bulb": _obj_bulb, "tent": _obj_tent, "wheelchair": _obj_wheelchair,
    "satellite": _obj_satellite, "submarine": _obj_submarine,
    "tank_vehicle": _obj_tank, "tractor": _obj_tractor,
    "bullock_cart": _obj_cart,
}



def _obj_generic(m, x, y, s, color, rng, label):
    main = _c(color, (0.3, 0.58, 0.64))
    m.cylinder(x, y, 0, 5.6 * s, 0.65 * s, (0.62, 0.6, 0.56), seg=28)
    m.cylinder(x, y, 0.65 * s, 4.6 * s, 0.55 * s, (0.72, 0.7, 0.66), seg=28)
    seed = sum(ord(c) for c in label)
    form = seed % 4
    if form == 0:
        m.sphere(x, y, 6.4 * s, 3.7 * s, 3.7 * s, 4.6 * s, main, seg=28,
                 rings=20)
        m.cylinder(x, y, 1.2 * s, 1.5 * s, 2.2 * s, _shade(main, 0.72),
                   seg=20)
    elif form == 1:
        m.box(x, y, 5.6 * s, 6.6 * s, 6.6 * s, 8.8 * s, main, rot=0.35)
        m.box(x, y, 10.35 * s, 5.0 * s, 5.0 * s, 0.7 * s, _shade(main, 0.75),
              rot=0.35)
    elif form == 2:
        m.cylinder(x, y, 1.2 * s, 3.4 * s, 8.8 * s, main, seg=28, r2=2.2 * s)
        m.sphere(x, y, 10.7 * s, 2.35 * s, 2.35 * s, 2.35 * s,
                 _shade(main, 1.18), seg=24, rings=17)
    else:
        m.cone(x, y, 1.2 * s, 4.4 * s, 10.5 * s, main, seg=28)
        m.sphere(x, y, 12.35 * s, 0.95 * s, 0.95 * s, 0.95 * s,
                 (0.92, 0.72, 0.3), seg=18, rings=13)
    # Detail layer so an unknown thing still reads as a designed object:
    # orbit ring with accent beads, side panels, top finial, base plaque.
    accent = _shade(main, 1.35)
    for i in range(30):
        a = 2 * math.pi * i / 30
        m.sphere(x + 5.15 * s * math.cos(a), y + 5.15 * s * math.sin(a),
                 (6.1 + 1.15 * math.sin(a * 2)) * s, 0.17 * s, 0.17 * s,
                 0.17 * s, accent, seg=8, rings=6)
    for i in range(6):
        a = 2 * math.pi * i / 6 + 0.4
        m.sphere(x + 5.15 * s * math.cos(a), y + 5.15 * s * math.sin(a),
                 (6.1 + 1.15 * math.sin(a * 2)) * s, 0.52 * s, 0.52 * s,
                 0.52 * s, _jit(rng, accent, 0.12), seg=13, rings=10)
    for sx in (-1, 1):
        m.box(x + sx * 4.35 * s, y, 4.4 * s, 0.5 * s, 4.6 * s, 5.6 * s,
              _shade(main, 0.78))
        m.box(x + sx * 4.68 * s, y, 4.4 * s, 0.18 * s, 3.6 * s, 4.4 * s,
              accent)
    m.box(x, y - 5.05 * s, 1.65 * s, 4.6 * s, 0.35 * s, 1.5 * s,
          (0.85, 0.7, 0.34))                            # name plaque
    for i in range(8):
        a = 2 * math.pi * i / 8
        _bush(m, x + 7.4 * s * math.cos(a), y + 7.4 * s * math.sin(a), 0.85,
              rng)
    return [f"detailed 3D interpretation of your words: {label}, with "
            "base plinth, main body, orbit ring, side panels and plaque. "
            "Bolo to isko aur badal dunga, rang, size ya parts add karke"]


def _build_object(kind, m, x, y, s, color, rng, label=""):
    if kind in ("building", "school", "hospital", "office", "mall",
                "factory", "warehouse", "hotel"):
        return _obj_building_like(kind, m, x, y, s, color, rng)
    dispatch = {
        "house": _obj_house, "temple": _obj_temple, "church": _obj_church,
        "mosque": _obj_mosque, "castle": _obj_castle, "tower": _obj_tower,
        "station": _obj_station, "airport": _obj_airport,
        "stadium": _obj_stadium, "bridge": _obj_bridge,
        "village": _obj_village, "city": _obj_city, "street": _obj_street,
        "forest": _obj_forest, "mountain": _obj_mountain, "lake": _obj_lake,
        "river": _obj_river, "pool": _obj_pool, "field": _obj_field,
        "fountain": _obj_fountain, "table": _obj_table, "sofa": _obj_sofa,
        "bed": _obj_bed, "car": _obj_car, "bus": _bus, "truck": _truck,
        "train": _train, "boat": _boat, "helicopter": _helicopter,
        "airplane": _airplane, "rocket": _rocket, "robot": _robot,
    }
    if kind in dispatch:
        return dispatch[kind](m, x, y, s, color, rng)
    if kind in EVERYDAY_BUILDERS:
        return EVERYDAY_BUILDERS[kind](m, x, y, s, color, rng)
    if kind == "clock":
        return _obj_watch(m, x, y, s, color, rng, wall=True)
    if kind == "drum":
        body = _c(color, (0.78, 0.3, 0.26))
        m.cylinder(x, y, 0, 3.6 * s, 4.6 * s, body, seg=30)
        m.cylinder(x, y, 4.6 * s, 3.75 * s, 0.35 * s, (0.96, 0.93, 0.85),
                   seg=30)
        m.cylinder(x, y, 0, 3.75 * s, 0.35 * s, (0.96, 0.93, 0.85), seg=30)
        for i in range(10):
            a = 2 * math.pi * i / 10
            _beam(m, (x + 3.68 * s * math.cos(a), y + 3.68 * s * math.sin(a),
                      0.35 * s),
                  (x + 3.68 * s * math.cos(a + 0.63),
                   y + 3.68 * s * math.sin(a + 0.63), 4.6 * s), 0.11 * s,
                  (0.9, 0.85, 0.7), seg=7)
        for sx in (-1, 1):
            _beam(m, (x + sx * 4.6 * s, y - 1.5 * s, 7.6 * s),
                  (x + sx * 0.9 * s, y, 5.15 * s), 0.17 * s,
                  (0.72, 0.52, 0.34), seg=9)
            m.sphere(x + sx * 4.85 * s, y - 1.6 * s, 7.85 * s, 0.5 * s,
                     0.5 * s, 0.5 * s, (0.82, 0.62, 0.42), seg=12, rings=9)
        return ["drum with skin heads, rope tensioning and two sticks"]
    if kind == "shield":
        return _obj_sword(m, x, y, s, color, rng, shield=True)
    if kind == "wardrobe":
        return _obj_wardrobe(m, x, y, s, color, rng)
    if kind == "shelf":
        return _obj_wardrobe(m, x, y, s, color, rng, shelf=True)
    if kind == "swing":
        return _obj_swing(m, x, y, s, color, rng)
    if kind == "slide":
        return _obj_swing(m, x, y, s, color, rng, slide=True)
    if kind in ("stethoscope", "syringe"):
        return _obj_medical(m, x, y, s, color, rng, kind=kind)
    if kind in ("microscope", "telescope"):
        return _obj_scope(m, x, y, s, color, rng,
                          telescope=(kind == "telescope"))
    if kind == "park":
        return _obj_park(m, x, y, s, color, rng)
    if kind == "garden":
        return _obj_park(m, x, y, s, color, rng, garden=True)
    if kind == "terrain":
        return _obj_mountain(m, x, y, s, color, rng)
    if kind == "tree":
        _tree(m, x, y, 1.65 * s, rng, clusters=110)
        _bush(m, x - 3.4 * s, y - 2.4 * s, 1.0, rng)
        _bush(m, x + 3.6 * s, y - 2.0 * s, 0.9, rng)
        return ["branched tree with leaf clusters and bushes"]
    if kind == "plant":
        m.cylinder(x, y, 0, 1.25 * s, 1.55 * s, _c(color, (0.68, 0.36, 0.24)),
                   seg=22, r2=1.6 * s)
        m.cylinder(x, y, 1.5 * s, 1.48 * s, 0.28 * s, (0.3, 0.22, 0.15),
                   seg=22)
        for i in range(13):
            a = 2 * math.pi * i / 13 + rng.uniform(-0.2, 0.2)
            top = (x + rng.uniform(0.5, 1.5) * s * math.cos(a),
                   y + rng.uniform(0.5, 1.5) * s * math.sin(a),
                   rng.uniform(4.4, 6.2) * s)
            _beam(m, (x, y, 1.65 * s), top, 0.07 * s, (0.22, 0.46, 0.2),
                  seg=7, r2=0.04 * s)
            for lv in range(6):
                t = lv / 5
                _leaf(m, x + (top[0] - x) * t, y + (top[1] - y) * t,
                      2.4 * s + (top[2] - 2.4 * s) * t, 1.15 * s, 0.2,
                      a + rng.uniform(-1, 1), rng.uniform(0.05, 0.5),
                      _jit(rng, rng.choice(GREENS), 0.1))
        return ["potted plant with branching stems and shaped leaves"]
    if kind == "chair":
        _floor(m, x, y, 7 * s, 7 * s, rng)
        wood = _c(color, (0.52, 0.36, 0.22))
        m.box(x, y, 2.05 * s, 2.6 * s, 2.5 * s, 0.32 * s, wood)
        m.box(x, y - 0.1 * s, 2.38 * s, 2.35 * s, 2.2 * s, 0.36 * s,
              (0.35, 0.52, 0.55))
        for sx in (-1, 1):
            for sy in (-1, 1):
                _beam(m, (x + sx * 1.12 * s, y + sy * 1.05 * s, 0),
                      (x + sx * 1.05 * s, y + sy * 1.0 * s, 1.95 * s),
                      0.15 * s, wood, seg=9)
            _beam(m, (x + sx * 1.08 * s, y + 1.08 * s, 2.0 * s),
                  (x + sx * 1.15 * s, y + 1.32 * s, 5.15 * s), 0.15 * s,
                  wood, seg=9)
        for i in range(3):
            m.box(x, y + (1.2 + i * 0.07) * s, (3.35 + i * 0.78) * s,
                  2.3 * s, 0.2 * s, 0.58 * s, wood)
        return ["wooden chair with cushion and slatted back"]
    if kind == "lamp":
        return _obj_lamp(m, x, y, s, color, rng)
    if kind == "person":
        _person(m, x, y, rng)
        return ["person"]
    if kind in ("dog", "elephant", "horse", "cow"):
        return _animal(m, kind, x, y, s, color, rng)
    if kind in ("box", "cylinder", "sphere", "cone"):
        main = _c(color, (0.35, 0.62, 0.66))
        if kind == "box":
            m.box(x, y, 3.1 * s, 6.2 * s, 6.2 * s, 6.2 * s, main, rot=0.3)
        elif kind == "cylinder":
            m.cylinder(x, y, 0, 3.1 * s, 7.4 * s, main, seg=36)
        elif kind == "sphere":
            m.sphere(x, y, 3.6 * s, 3.6 * s, 3.6 * s, 3.6 * s, main, seg=36,
                     rings=24)
        else:
            m.cone(x, y, 0, 3.7 * s, 8.2 * s, main, seg=36)
        return [f"smooth shaded {kind}"]
    return _obj_generic(m, x, y, s, color, rng, label or kind)


def _layout(items):
    """Main object centre, the rest around it like a real place."""
    if len(items) == 1:
        return [(0.0, 0.0, 0.0)]
    positions = [(0.0, 6.0)]
    main_w, main_d = FOOTPRINT.get(items[0]["kind"], (16, 16))
    ring = []
    for i, item in enumerate(items[1:]):
        w, d = FOOTPRINT.get(item["kind"], (14, 14))
        # Front row first for vehicles, people, trees and small things.
        front = item["kind"] in ("car", "bus", "truck", "person", "tree",
                                 "plant", "lamp", "dog", "horse", "cow",
                                 "fountain", "pool")
        ring.append((i, item, w, d, front))
    front_items = [r for r in ring if r[4]]
    side_items = [r for r in ring if not r[4]]
    placed = {}
    if front_items:
        total = sum(r[2] * r[1].get("scale", 1) + 5 for r in front_items)
        cursor = -total / 2
        for i, item, w, d, _f in front_items:
            ww = w * item.get("scale", 1)
            placed[i] = (cursor + ww / 2, 6.0 - main_d / 2 - d / 2 - 7)
            cursor += ww + 5
    angles = [math.pi, 0, math.pi * 0.78, math.pi * 0.22,
              math.pi * 1.25, -math.pi * 0.25, math.pi / 2]
    for j, (i, item, w, d, _f) in enumerate(side_items):
        a = angles[j % len(angles)]
        layer = 1 + j // len(angles)
        rx = (main_w / 2 + w / 2 + 1) * layer
        ry = (main_d / 2 + d / 2 + 1) * layer
        placed[i] = (rx * math.cos(a), 6.0 + ry * math.sin(a))
    for i in range(len(items) - 1):
        positions.append(placed[i])
    positions = [(px, py, 0.0) for px, py in positions]
    kinds = [i["kind"] for i in items]
    if "mountain" in kinds or "terrain" in kinds:
        mi = kinds.index("mountain") if "mountain" in kinds else kinds.index("terrain")
        main = kinds[0]
        if mi != 0 and main in ("castle", "house", "temple", "church",
                                "mosque", "tower", "building", "hotel"):
            # "castle on a mountain": mountain centre, castle on top.
            mx, my, _ = positions[mi]
            positions[mi] = (positions[0][0], positions[0][1], 0.0)
            positions[0] = (positions[0][0], positions[0][1] + 4.0,
                            17.0 * items[0].get("scale", 1.0))
    return positions


def build_scene(spec):
    objects = spec.get("objects") or parse_description(
        spec.get("description") or "")
    if not objects:
        raise ValueError("Tell me what to build in your own words, for "
                         "example: ek school banao ped aur car ke saath")
    clean = []
    for o in objects[:14]:
        kind = str(o.get("kind") or "generic").lower()
        if kind == "field crop" or kind == "crop":
            kind = "field"
        clean.append({
            "kind": kind,
            "label": str(o.get("label") or LABELS.get(kind, kind))[:60],
            "count": max(1, min(12, int(o.get("count") or 1))),
            "color": o.get("color"),
            "scale": max(0.35, min(2.2, float(o.get("scale") or 1.0))),
        })
    items = []
    for o in clean:
        items.extend([o] * o["count"])
    items = items[:36]
    seed = spec.get("seed")
    seed = int(seed) if seed not in (None, "") else random.randrange(1 << 30)
    rng = random.Random(seed)
    positions = _layout(items)
    m = Mesh()
    # Ground sized to the scene the user described.
    xs, ys = [], []
    for item, (px, py, _pz) in zip(items, positions):
        w, d = FOOTPRINT.get(item["kind"], (16, 16))
        sc = item["scale"]
        xs += [px - w * sc / 2, px + w * sc / 2]
        ys += [py - d * sc / 2, py + d * sc / 2]
    gw = max(17.0, max(xs) - min(xs) + 13)
    gd = max(15.0, max(ys) - min(ys) + 13)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    urban = items[0]["kind"] in ("building", "office", "mall", "hotel",
                                 "hospital", "school", "city", "street",
                                 "station", "airport", "factory",
                                 "warehouse", "stadium")
    _patch_grid(m, cx, cy, gw, gd, 18, 14,
                [(0.56, 0.58, 0.56), (0.5, 0.53, 0.52), (0.62, 0.63, 0.6)]
                if urban else
                [(0.28, 0.52, 0.28), (0.34, 0.58, 0.32), (0.24, 0.46, 0.26)],
                rng, z=-0.04)
    if any(i["kind"] in ("car", "bus", "truck") for i in items) and not urban:
        m.box(cx, min(ys) - 4, 0.0, gw * 0.92, 7.5, 0.08, (0.17, 0.18, 0.2))
        for i in range(14):
            m.box(cx - gw * 0.42 + i * gw * 0.065, min(ys) - 4, 0.07,
                  gw * 0.03, 0.26, 0.04, (0.93, 0.9, 0.78))
    notes = []
    for item, (px, py, _pz) in zip(items, positions):
        notes.extend(_build_object(item["kind"], m, px, py, item["scale"],
                                   item.get("color"), rng, item["label"]))
    # A few trees and people make it feel like a real place, unless the
    # scene is a single indoor object.
    if len(items) > 1 and items[0]["kind"] not in ("table", "sofa", "bed",
                                                   "chair", "robot"):
        for dx, dy in ((-gw / 2 + 6, gd / 2 - 6), (gw / 2 - 6, gd / 2 - 6)):
            _tree(m, cx + dx, cy + dy, rng.uniform(0.75, 0.95), rng,
                  clusters=26)
    verts_arr = m.v
    bx = max(v[0] for v in verts_arr) - min(v[0] for v in verts_arr)
    by = max(v[1] for v in verts_arr) - min(v[1] for v in verts_arr)
    bz = max(v[2] for v in verts_arr) - min(v[2] for v in verts_arr)
    with tempfile.TemporaryDirectory() as tmp:
        glb_path, ply_path = Path(tmp) / "model.glb", Path(tmp) / "model.ply"
        verts, faces = write_glb(m, glb_path)
        write_ply(m, ply_path)
        glb_b64 = base64.b64encode(glb_path.read_bytes()).decode()
        ply_b64 = base64.b64encode(ply_path.read_bytes()).decode()
    label = spec.get("label") or describe_objects(clean)
    return {
        "generated_live": True, "pre_made": False,
        "detail_level": "advanced free-form scene",
        "type": "scene", "label": label, "seed": seed,
        "description": spec.get("description") or label,
        "objects": clean,
        "dimensions_source": "realistic proportions chosen by TwinEarth.ai",
        "input": {"type": "scene", "width_m": round(bx, 2),
                  "depth_m": round(by, 2), "height_m": round(bz, 2),
                  "floors": None, "color": "as described by you"},
        "vertices": verts, "faces": faces,
        "footprint_m2": round(bx * by, 2),
        "bounding_volume_m3": round(bx * by * bz, 2),
        "notes": [f"Built from your words: {describe_objects(clean)}"] + notes,
        "glb_b64": glb_b64, "ply_b64": ply_b64,
        "filename": "twinearth-your-scene-advanced",
        "honesty": "Detailed model generated just now from your own "
                   "description on this website. It is a generated "
                   "interpretation, not a measured scan of a real place. "
                   "Your photo or map place models the real object or place.",
    }
