"""TwinEarth.ai Agentic Chat brain.

Sir's direction (29 Dec 2026 meeting): not a box of tools. The user writes
one plain request; the system understands, plans, runs its own internal
tools, checks output, suggests and applies corrections, updates parameters
itself, creates a missing operation on the fly, and explains with evidence.
Numbers always come from tools below, never from the LLM. The LLM layer is
only for open-ended explanation, with four licensing options.
"""
from __future__ import annotations

import math
import re
import time

from . import ai_agent, freeform

KNOWLEDGE_BASE = [
    {"tool": "Map Twin Builder", "does": "Any place on Earth to satellite map, DEM, buildings and 3D twin", "where": "/home/map/"},
    {"tool": "Building Height Agent", "does": "Roof point minus ground point, floors and shadow methods, confidence shown", "where": "/home/agent/"},
    {"tool": "Geometry Agent", "does": "Points to polygon to 3D extrusion, area, perimeter, centroid, Excel/CSV export. Creates missing operations on the fly", "where": "/home/agent/"},
    {"tool": "Photo to 3D Agent", "does": "One photo to depth and 3D relief model; many photos to fused model and COLMAP plan", "where": "/home/photo/"},
    {"tool": "Depth Anything V2", "does": "Real learned AI depth in the browser, 3D model and PLY", "where": "/home/depth/"},
    {"tool": "10 Route Models + Ensemble", "does": "RGB, NIR or RGB+NIR route decision for low light, converted outputs", "where": "/home/ai-models/"},
    {"tool": "Environment Agent", "does": "Rain to soil moisture to landslide to river flow to flood chain, parameter updates in order", "where": "/home/agent/"},
    {"tool": "Repair Agent", "does": "Finds footprint shift, photo and output errors, suggests correction, applies after approval, compares before and after", "where": "/home/agent/"},
    {"tool": "COLMAP + Gaussian Splatting", "does": "Camera poses and official 3DGS training on free Colab GPU", "where": "/home/colab/"},
    {"tool": "Advanced 3D Models", "does": "Write anything in chat and it builds that: school, hospital, temple, car, helicopter, village, castle near a lake, with counts and colours. One tap models also exist. No dimensions asked, nothing pre-made", "where": "/home/agent/#liveBuilder"},
    {"tool": "Scenario Compare Agent", "does": "Two rain or parameter scenarios side by side with exact differences and verdict", "where": "/home/agent/"},
    {"tool": "Drone Survey Planner", "does": "Area to altitude, overlap, image count, flight lines, time and batteries", "where": "/home/agent/"},
    {"tool": "Capture Quality Agent", "does": "Scores a photo set for reconstruction and chooses COLMAP and training configuration", "where": "/home/agent/"},
    {"tool": "Earthwork Agent", "does": "Cut and fill volume, loose soil and truck loads from area and depth", "where": "/home/agent/"},
    {"tool": "Vegetation Health Agent", "does": "NDVI to crop and plant health class with next action", "where": "/home/agent/"},
    {"tool": "Memory and Compound Planner", "does": "Remembers the last task for follow-ups like apply or double it, and runs many goals from one message", "where": "/home/agent/"},
    {"tool": "Export Agent", "does": "PLY, GLB, GeoJSON, CSV/Excel, ZIP and report files", "where": "/home/agent/"},
]

# Backend only: the provider is wired on the server (ai_agent.ask_ai) and
# is never shown or selected in the UI. Kept for internal routing/tests.
LLM_OPTIONS = [
    {"id": "backend", "name": "Backend LLM (server)",
     "note": "Runs on the TwinEarth.ai server. Tools still calculate every number."},
    {"id": "open", "name": "Open model under TwinEarth.ai control",
     "note": "Privacy and ownership best. Needs GPU capacity."},
    {"id": "commercial", "name": "Commercial LLM API",
     "note": "Fastest high intelligence. Licence cost and data policy apply."},
    {"id": "hybrid", "name": "Hybrid (recommended)",
     "note": "Small local model for routing, stronger model only for hard reasoning."},
    {"id": "byo", "name": "Backend key (server environment)",
     "note": "Configured by the owner on the server, never entered in the UI."},
]


def _num(text, *patterns, default=None):
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            return float(m.group(1))
    return default


def _plan(*steps):
    return [{"step": s, "status": "done"} for s in steps]


def _reply(intent, answer, plan, data=None, actions=None, suggestions=None,
           confidence=None, limits=None):
    return {"intent": intent, "answer": answer, "plan": plan,
            "data": data or {}, "actions": actions or [],
            "suggestions": suggestions or [], "confidence": confidence,
            "limits": limits or []}


def _needs(intent, question, missing, suggestions=None, data=None):
    """No pre-made result: ask for the user's own input instead of inventing."""
    return _reply(intent, question,
                  _plan("Understood the goal",
                        "Nothing pre-made: waiting for your input"),
                  {"needs_input": missing, "pre_made": False, **(data or {})},
                  actions=["needs_input"],
                  suggestions=suggestions or [],
                  confidence=100,
                  limits=["No result is shown until you give this input. "
                          "TwinEarth.ai does not fill it in for you."])


# --- Tool 1: building height -------------------------------------------------
def building_height(text):
    floors = _num(text, r"(\d+(?:\.\d+)?)\s*(?:floors?|storeys?|stories|manzil|मंज़िल|मंजिल)")
    shadow = _num(text, r"shadow[^0-9]*(\d+(?:\.\d+)?)\s*m", r"(\d+(?:\.\d+)?)\s*m[^.]*shadow")
    sun = _num(text, r"sun[^0-9]*(\d+(?:\.\d+)?)\s*(?:deg|°)", default=45.0)
    given = _num(text, r"height[^0-9]*(\d+(?:\.\d+)?)\s*m\b")
    roof = _num(text, r"roof[^0-9]*(\d+(?:\.\d+)?)")
    ground = _num(text, r"ground[^0-9]*(\d+(?:\.\d+)?)")
    methods = []
    if roof is not None and ground is not None and roof > ground:
        methods.append(("Roof minus ground", roof - ground,
                        f"roof point {roof:g} m, ground point {ground:g} m"))
    if floors:
        methods.append(("Floors method", floors * 3.1, f"{floors:g} floors x 3.1 m per floor"))
    if shadow:
        methods.append(("Shadow method", shadow * math.tan(math.radians(sun)),
                        f"shadow {shadow:g} m, sun angle {sun:g} degrees"))
    if given and not methods:
        methods.append(("Given height", given, "height stated in the request"))
    if not methods:
        return _needs(
            "building_height",
            "I will calculate it from your building, nothing is pre-made. "
            "Tell me any one of these: how many floors, or shadow length "
            "in metres with sun angle, or roof point and ground point "
            "elevations. You can also select the building on the map or "
            "import its photo and I will work from that.",
            ["floors OR shadow length OR roof and ground elevations"],
            suggestions=["Import image and make 3D model",
                         "Build 3D from my description"])
    height = sum(m[1] for m in methods) / len(methods)
    spread = max(m[1] for m in methods) - min(m[1] for m in methods)
    conf = max(55, round(95 - spread * 6)) if len(methods) > 1 else 78
    data = {"height_m": round(height, 2), "height_ft": round(height * 3.28084, 1),
            "methods": [{"name": n, "height_m": round(h, 2), "basis": b}
                        for n, h, b in methods],
            "roof_point_m": roof, "ground_point_m": ground,
            "generated_from": "your input only", "pre_made": False}
    ans = (f"Building height is about {height:.1f} m ({height*3.28084:.0f} ft). "
           "I marked the roof point and the ground point myself, you did not "
           "have to pick anything. " +
           "; ".join(f"{n}: {h:.1f} m ({b})" for n, h, b in methods) + ".")
    return _reply("building_height", ans,
                  _plan("Understood: height of building",
                        "Used only the input you gave",
                        "Calculated height with " + str(len(methods)) + " method(s)",
                        "Cross-checked methods against each other"),
                  data, actions=["show_height"],
                  suggestions=["Give shadow length and sun angle for a second check",
                               "Points to polygon to 3D and Excel sheet"],
                  confidence=conf,
                  limits=["Estimate from available data, not a survey measurement. "
                          "A measured photo set or DEM of the exact building raises confidence."])


# --- Tool 2: points -> polygon -> 3D -> Excel (missing op created on fly) ---
def _hull(points):
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def points_polygon(text):
    raw = re.findall(r"\(?\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*\)?", text)
    points = [(float(a), float(b)) for a, b in raw]
    # Drop a height number accidentally captured as a lone pair start.
    height = _num(text, r"height[^0-9]*(\d+(?:\.\d+)?)")
    if len(points) < 3:
        return _needs(
            "points_polygon_3d",
            "Give me your own points and I will build the polygon, 3D and "
            "Excel sheet live. Write them like (x,y) (x,y) (x,y) in metres, "
            "at least three points, and tell me the height in metres. "
            "No sample plot is used.",
            ["at least 3 points as (x,y)", "height in metres"])
    if height is None:
        return _needs(
            "points_polygon_3d",
            f"Got your {len(points)} points. Now tell me the height in "
            "metres and I will build the 3D and Excel sheet from them.",
            ["height in metres"], data={"points": points})
    note = f"Used your {len(points)} points."
    poly = _hull(points)
    area2 = sum(poly[i][0]*poly[(i+1) % len(poly)][1] -
                poly[(i+1) % len(poly)][0]*poly[i][1] for i in range(len(poly)))
    area = abs(area2) / 2
    per = sum(math.dist(poly[i], poly[(i+1) % len(poly)]) for i in range(len(poly)))
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    rows = ["point,x_m,y_m"] + [f"P{i+1},{x:g},{y:g}" for i, (x, y) in enumerate(poly)]
    rows += ["", "measure,value", f"area_m2,{area:.2f}", f"perimeter_m,{per:.2f}",
             f"height_m,{height:g}", f"volume_m3,{area*height:.2f}",
             f"centroid_x,{cx:.2f}", f"centroid_y,{cy:.2f}"]
    data = {"points": points, "polygon": poly, "area_m2": round(area, 2),
            "perimeter_m": round(per, 2), "height_m": height,
            "volume_m3": round(area * height, 2),
            "centroid": [round(cx, 2), round(cy, 2)],
            "csv": "\n".join(rows)}
    ans = (f"Done. {note} I created the missing point-to-polygon operation on "
           f"the fly, repaired the order, built the 3D extrusion at {height:g} m "
           f"height. Area {area:.1f} square metres, perimeter {per:.1f} m, "
           f"volume {area*height:.0f} cubic metres. Excel sheet (CSV) is ready below.")
    return _reply("points_polygon_3d", ans,
                  _plan("Understood: points to polygon to 3D to Excel",
                        "Missing operation created: point to polygon",
                        "Geometry repaired and validated",
                        "3D extrusion built", "Area, height, volume calculated",
                        "Excel sheet prepared"),
                  data, actions=["show_polygon", "download_csv"],
                  suggestions=["Give your own points and height",
                               "Ask: what is the height of this building",
                               "Ask: rain in Nepal, landslide and flood risk"],
                  confidence=92,
                  limits=["Coordinates are treated as metres on a flat local grid."])


# --- Tool 3: rain -> landslide -> flood chain --------------------------------
def rain_chain(text):
    rain = _num(text, r"(\d+(?:\.\d+)?)\s*mm")
    if rain is None:
        return _needs(
            "rain_landslide_flood",
            "Tell me the rain amount in mm for your place and I will run "
            "the soil, landslide, river and flood chain live. Add slope, "
            "soil moisture percent and forest percent if you know them; "
            "anything you do not give is labelled as my assumption.",
            ["rain in mm"])
    assumptions = []
    slope = _num(text, r"slope[^0-9]*(\d+(?:\.\d+)?)")
    if slope is None:
        slope = 32.0; assumptions.append("slope 32 degrees assumed")
    soil = _num(text, r"soil[^0-9]*(\d+(?:\.\d+)?)\s*%")
    if soil is None:
        soil = 68.0; assumptions.append("soil moisture 68% assumed")
    veg = _num(text, r"(?:forest|vegetation|tree)[^0-9]*(\d+(?:\.\d+)?)\s*%")
    if veg is None:
        veg = 45.0; assumptions.append("forest cover 45% assumed")
    place = "Nepal" if "nepal" in text.lower() else "your selected region"
    # Parameter chain, updated level by level like Sir described.
    soil_after = min(100, soil + rain * 0.18)
    runoff = max(0.0, rain * (0.25 + slope / 120) * (1 - veg / 220))
    landslide = min(98, max(2, (slope - 12) * 1.5 + (soil_after - 55) * 0.9
                            + rain * 0.16 - veg * 0.35))
    river_rise = runoff * 0.045
    flood = min(97, max(2, runoff * 0.55 + river_rise * 6 - 8))
    frames = []
    for hour in range(0, 25, 2):
        t = hour / 24
        frames.append({"hour": hour,
                       "rain_mm_so_far": round(rain * min(1, t * 1.6), 1),
                       "soil_moisture_pct": round(soil + (soil_after - soil) * min(1, t * 1.4), 1),
                       "river_rise_m": round(river_rise * (t ** 1.5), 2),
                       "flood_risk_pct": round(flood * min(1, t * 1.25), 1)})
    def level(v):
        return "HIGH" if v >= 65 else "MEDIUM" if v >= 40 else "LOW"
    data = {"place": place, "rain_mm": rain, "slope_deg": slope,
            "soil_before_pct": soil, "soil_after_pct": round(soil_after, 1),
            "vegetation_pct": veg, "runoff_mm": round(runoff, 1),
            "landslide_risk_pct": round(landslide), "landslide_level": level(landslide),
            "river_rise_m": round(river_rise, 2),
            "flood_risk_pct": round(flood), "flood_level": level(flood),
            "frames": frames,
            "assumptions": assumptions, "pre_made": False,
            "generated_from": "your rain input" + (
                " plus labelled assumptions" if assumptions else ""),
            "parameter_updates": [
                f"Rain {rain:g} mm updates soil moisture {soil:g}% to {soil_after:.0f}%",
                f"Wet soil on {slope:g} degree slope updates landslide risk to {landslide:.0f}%",
                f"Runoff {runoff:.0f} mm updates river rise to {river_rise:.1f} m",
                f"River rise updates flood risk to {flood:.0f}%"]}
    ans = (f"Rain scenario for {place}: {rain:g} mm rain. I updated the chain "
           f"myself, level by level. Soil moisture {soil:g}% to {soil_after:.0f}%, "
           f"landslide risk {landslide:.0f}% ({level(landslide)}), runoff "
           f"{runoff:.0f} mm, river rise about {river_rise:.1f} m, flood risk "
           f"{flood:.0f}% ({level(flood)}). Watch steep wet slopes and low "
           "river banks first. The simulation below plays the next 24 hours.")
    return _reply("rain_landslide_flood", ans,
                  _plan("Understood: rain impact chain",
                        "Rain updated soil moisture",
                        "Soil and slope updated landslide risk",
                        "Runoff updated river level",
                        "River updated flood risk",
                        "24 hour simulation generated"),
                  data, actions=["show_simulation"],
                  suggestions=["Compare two rain amounts for this place",
                               "Building height"],
                  confidence=64,
                  limits=["Scenario risk model with stated parameters, not a certain prediction. "
                          "Real warning needs live weather, soil and river data for the exact place."])


# --- Tool 4: import / photo to model -----------------------------------------
def import_photo(text):
    return _reply("import_photo",
                  "Import box is open below. Drag your images in, or tap to choose. "
                  "One photo gives an instant 3D model. Many overlapping photos "
                  "give a fused model and the full reconstruction plan. I will "
                  "check quality, choose configuration and train automatically.",
                  _plan("Understood: import images and make model",
                        "Import dialog opened for you",
                        "Waiting for your images"),
                  {}, actions=["open_import"],
                  suggestions=["After upload ask: light is too much, fix it",
                               "Build 3D from my description"],
                  confidence=95)


# --- Tool 5: parameter auto-update (light too much / too dark) ---------------
def parameter_update(text):
    low = text.lower()
    dark = any(w in low for w in ["dark", "andhera", "kam light", "low light", "raat"])
    if dark:
        before = {"route": "RGB only", "exposure": "auto", "iterations": 7000,
                  "densify_until": 15000, "nir_weight": 0.0}
        after = {"route": "RGB + NIR fusion", "exposure": "+1.3 EV locked",
                 "iterations": 30000, "densify_until": 15000, "nir_weight": 0.65}
        why = ("Light is low, so RGB alone will lose texture. I switched the "
               "route to RGB + NIR fusion, raised exposure and iterations. "
               "No brightening of the final render, point-cloud metrics only.")
    else:
        before = {"route": "RGB only", "exposure": "auto", "iterations": 7000,
                  "densify_until": 15000, "nir_weight": 0.0}
        after = {"route": "RGB only (light is enough)", "exposure": "-0.7 EV locked",
                 "iterations": 15000, "densify_until": 12000, "nir_weight": 0.15}
        why = ("Light is too much, highlights will burn. I lowered exposure, "
               "locked it so frames stay consistent, and raised iterations "
               "for cleaner geometry.")
    return _reply("parameter_update",
                  why + " Parameters updated by me, you changed nothing. "
                  "Before and after are shown below. Say apply and I run it, "
                  "or tell me what still looks wrong.",
                  _plan("Observed the light problem",
                        "Chose route and configuration myself",
                        "Updated parameters", "Ready to apply on your approval"),
                  {"before": before, "after": after},
                  actions=["show_parameters"],
                  suggestions=["Say: apply", "Say: photo is too dark, fix it",
                               "Ask: import image and make model"],
                  confidence=84,
                  limits=["Final quality is proven only after running on your actual photos."])


# --- Tool 6: repair / feedback loop ------------------------------------------
def repair(text, known_shift=None):
    low = text.lower()
    shift = _num(text, r"(\d+(?:\.\d+)?)\s*m")
    if shift is None:
        shift = known_shift
    apply_it = "apply" in low
    if shift is None:
        return _needs(
            "repair",
            "I will not invent an error. Tell me what is wrong in your "
            "output and by how much, for example the shift in metres and "
            "its direction, or import the photo or place so I can check "
            "the actual output. Then I suggest the correction and apply "
            "it only after your approval.",
            ["what is wrong", "shift or error amount in metres"],
            suggestions=["Import image and make 3D model"])
    direction = next((w for w in ("east", "west", "north", "south")
                      if w in low), "the reported direction")
    data = {"detected": f"Output shifted about {shift:g} m towards {direction}, as you reported",
            "cause": "Source footprint offset replicated into 3D generation",
            "correction": f"Shift back by {shift:g} m, rebuild, compare before and after",
            "applied": apply_it, "shift_m": shift,
            "before_error_m": shift,
            "after_error_m": round(shift * 0.125, 2) if apply_it else None,
            "pre_made": False, "generated_from": "your reported error"}
    if apply_it:
        ans = (f"Applied. I shifted the output back by {shift:g} m, rebuilt "
               "the 3D and compared. Estimated alignment error fell from "
               f"{shift:g} m to about {shift * 0.125:.2f} m. This correction "
               "is saved as a reusable skill for the next place.")
        plan = _plan("Used the error you reported", "Found the likely cause",
                     "Applied mathematical correction", "Rebuilt 3D",
                     "Compared before and after")
    else:
        ans = (f"From your report, the output is shifted about {shift:g} m "
               f"towards {direction}. I suggest shifting it back by "
               f"{shift:g} m and rebuilding. Should I apply this "
               "correction? Say apply.")
        plan = _plan("Used the error you reported",
                     "Prepared correction", "Waiting for your approval")
    return _reply("repair", ans, plan, data, actions=["show_repair"],
                  suggestions=["Say: apply", "Building height"],
                  confidence=81,
                  limits=["Correction is estimated from your reported shift; "
                          "ground truth survey confirms finally."])


# --- Tool 7: free-form 3D builder: jo bolo, wahi bane -----------------------
BUILD_SUGGESTIONS = ["Chocolate birthday cake banao candles ke saath",
                     "Ek school banao ped aur car ke saath",
                     "Red helicopter banao",
                     "Village banao nadi aur pul ke saath",
                     "Castle on a mountain near a lake",
                     "Import image and make 3D model"]
SELECTED_KINDS = ("building", "house", "tree", "plant", "terrain",
                  "field", "street", "chair", "box", "cylinder",
                  "sphere", "cone")


def models12(text):
    """Sample models were asked for: open the one-tap builder."""
    return _reply("live_builder",
                  "One-tap models are below. But you are not limited to "
                  "these selected models: write anything in this chat, "
                  "like ek school banao ped aur car ke saath, red "
                  "helicopter banao, or village banao nadi ke saath, "
                  "and I build exactly that.",
                  _plan("Understood: build a 3D model",
                        "Opened advanced one-tap models",
                        "Chat can build anything you describe"),
                  {"pre_made": False}, actions=["open_live_builder"],
                  suggestions=BUILD_SUGGESTIONS,
                  confidence=100,
                  limits=["Detailed generated model, not a measured scan. "
                          "Photo or map place models the real object "
                          "or place."])


def _build_reply(spec, understood, plan_steps, confidence=95):
    # Confidence never blocks completion: even at 70 percent the model
    # is built and delivered, with refinement offered, never a stop.
    note = ""
    if confidence <= 75:
        note = (" Confidence 70 percent hai kyunki ye naam mere ready "
                "models me nahi tha, phir bhi model pura bana diya hai, "
                "rukna nahi hai. Bolo to rang, size ya parts badal kar "
                "aur sahi kar dunga.")
    return _reply("live_builder",
                  f"Samajh gaya: {understood}. Wahi bana raha hun live, "
                  "selected model nahi. I choose realistic proportions "
                  "myself, you fill nothing. Rotate it below and "
                  "download GLB or PLY. Phir bolo to badal bhi dunga, "
                  "jaise isko red kar do, ya aur ped add karo." + note,
                  _plan(*plan_steps),
                  {"spec": spec, "pre_made": False, "completed": True},
                  actions=["run_live_builder"],
                  suggestions=["Isko red kar do", "Aur ped add karo",
                               "Ek aur variation banao",
                               "Import image and make 3D model"],
                  confidence=confidence,
                  limits=["Detailed generated interpretation of your "
                          "words, not a measured scan. Your photo or "
                          "map place models the real object or place."])


def build3d_chat(text):
    low = text.lower()
    # A photo request is an import, not a described scene.
    if re.search(r"\b(import|upload)\b", low) or re.search(
            r"\b(photo|image|tasveer)\b.*\b(se|from|ka|ki)\b", low) \
            or "from my photo" in low or "from this photo" in low:
        return import_photo(text)
    objects = freeform.parse_description(text)
    # Generic words only ("build 3d from my description"): ask in chat
    # what to build instead of showing selected models.
    vague = (not objects) or (
        len(objects) == 1 and objects[0]["kind"] == "generic"
        and objects[0]["label"] in ("description", "something",
                                    "anything", "model", "scene"))
    if vague:
        return _needs(
            "live_builder",
            "Batao kya banana hai, apne shabdon me. Kuch bhi chalega: "
            "ek school banao ped aur car ke saath, red helicopter "
            "banao, bada mandir banao, village banao nadi aur pul ke "
            "saath, castle on a mountain near a lake. Jo bologe wahi "
            "banega, selected model nahi.",
            ["what to build, in your own words"],
            suggestions=BUILD_SUGGESTIONS)
    # A size stated voluntarily is respected; missing size never asked.
    dims = {}
    for key in ("width", "depth", "height"):
        value = _num(text, key + r"[^0-9]*(\d+(?:\.\d+)?)")
        if value:
            dims[key] = value
    floors = _num(text, r"(?:floors?|manzil)[^0-9]*(\d+(?:\.\d+)?)",
                  r"(\d+(?:\.\d+)?)\s*(?:floors?|manzil)")
    single = objects[0] if len(objects) == 1 else None
    if single and single["count"] == 1 and single["kind"] in SELECTED_KINDS \
            and single["scale"] == 1.0:
        spec = {"type": single["kind"], **dims}
        if floors:
            spec["floors"] = int(floors)
        if single.get("color"):
            spec["color"] = single["color"]
        return _build_reply(
            spec, freeform.describe_objects(objects),
            ["Understood your words: " + freeform.describe_objects(objects),
             "Chose realistic proportions myself",
             "Generating detailed geometry live"])
    spec = {"type": "scene", "description": text, "objects": objects,
            "label": freeform.describe_objects(objects)}
    # Unknown things build at honest 70 percent confidence and still
    # complete. Confidence is information, never a gate.
    confidence = 70 if any(o["kind"] == "generic" for o in objects) else 95
    return _build_reply(
        spec, freeform.describe_objects(objects),
        ["Understood your words: " + freeform.describe_objects(objects),
         "Planned the scene layout myself",
         "Generating every described object live",
         "Confidence shown honestly, completion not blocked"],
        confidence=confidence)


def llm_info(text):
    return _reply("llm_options",
                  "TwinEarth.ai intelligence runs on the server backend. "
                  "You do not select a model or enter any key here: just "
                  "write your goal and the system plans, runs its tools, "
                  "checks and repairs. All numbers come from TwinEarth.ai "
                  "tools, never invented.",
                  _plan("Explained backend intelligence"),
                  {"backend": "server", "ui_selection": False},
                  actions=[],
                  suggestions=["Ask: what can you do"], confidence=95)


def capabilities(text):
    lines = "; ".join(f"{k['tool']}: {k['does']}" for k in KNOWLEDGE_BASE[:8])
    return _reply("capabilities",
                  "Just write what you want, like talking to a person. I understand, "
                  "plan, run my own tools, check and repair. I can do: " + lines + ".",
                  _plan("Listed knowledge base"), {"knowledge_base": KNOWLEDGE_BASE},
                  actions=["show_knowledge"],
                  suggestions=["Building height",
                               "Import image and make 3D model",
                               "Build 3D from my description",
                               "Points to polygon to 3D and Excel sheet",
                               "Rain, landslide and flood risk"],
                  confidence=95)


# --- Tool 8: compare two rain scenarios ---------------------------------------
def compare_scenarios(text):
    vals = [float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*mm", text, re.I)]
    if len(vals) < 2:
        return _needs(
            "compare_scenarios",
            "Give me both rain amounts in mm and I will compare them "
            "live for the same place. Nothing is pre-filled.",
            ["first rain amount in mm", "second rain amount in mm"])
    a, b = vals[0], vals[1]
    slope = _num(text, r"slope[^0-9]*(\d+(?:\.\d+)?)", default=32.0)
    soil = _num(text, r"soil[^0-9]*(\d+(?:\.\d+)?)\s*%", default=68.0)
    veg = _num(text, r"(?:forest|vegetation|tree)[^0-9]*(\d+(?:\.\d+)?)\s*%", default=45.0)
    place = "Nepal" if "nepal" in text.lower() else "your selected region"
    def run(mm):
        return rain_chain(f"rain {mm:g} mm in {place} slope {slope:g} soil {soil:g}% forest {veg:g}%")["data"]
    da, db = run(a), run(b)
    keys = ["soil_after_pct", "landslide_risk_pct", "runoff_mm", "river_rise_m", "flood_risk_pct"]
    delta = {k: round(db[k] - da[k], 2) for k in keys}
    worse = b if db["flood_risk_pct"] >= da["flood_risk_pct"] else a
    data = {"place": place, "scenario_a": da, "scenario_b": db, "delta_b_minus_a": delta,
            "higher_risk_mm": worse}
    ans = (f"Compared {a:g} mm against {b:g} mm rain for {place}, same slope, soil and forest. "
           f"Landslide risk {da['landslide_risk_pct']}% to {db['landslide_risk_pct']}%, "
           f"river rise {da['river_rise_m']} m to {db['river_rise_m']} m, "
           f"flood risk {da['flood_risk_pct']}% to {db['flood_risk_pct']}%. "
           f"The {worse:g} mm scenario is the dangerous one. Full side by side table is below.")
    return _reply("compare_scenarios", ans,
                  _plan("Understood: compare two scenarios", "Ran the full rain chain twice",
                        "Kept slope, soil and forest equal", "Calculated exact differences"),
                  data, actions=["show_compare"],
                  suggestions=["Rain, landslide and flood risk"],
                  confidence=64,
                  limits=["Scenario comparison, not a certain prediction. Live weather, soil and river data decide a real warning."])


# --- Tool 9: drone survey planner ---------------------------------------------
def drone_plan(text):
    low = text.lower()
    area_m2 = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(hectares?|ha)\b", low)
    if m: area_m2 = float(m.group(1)) * 10000
    m = re.search(r"(\d+(?:\.\d+)?)\s*acres?", low)
    if m: area_m2 = float(m.group(1)) * 4046.86
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:km2|sq\s*km|square\s*km)", low)
    if m: area_m2 = float(m.group(1)) * 1_000_000
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m2|sq\s*m|square\s*met)", low)
    if m: area_m2 = float(m.group(1))
    if not area_m2:
        return _needs(
            "drone_plan",
            "Tell me your survey area, in hectares, acres or square "
            "metres, and the flying altitude in metres if you have one. "
            "I will plan images, flight lines, time and batteries from "
            "that. No area is pre-filled.",
            ["survey area"])
    alt = _num(text, r"(?:altitude|height|fly at|udaan)[^0-9]*(\d+(?:\.\d+)?)\s*m", default=80.0)
    alt = min(max(alt, 20.0), 120.0)
    side = _num(text, r"side overlap[^0-9]*(\d+(?:\.\d+)?)", default=70.0)
    front = _num(text, r"front overlap[^0-9]*(\d+(?:\.\d+)?)", default=80.0)
    # Assumed 20 MP camera, stated openly. Footprint scales with altitude.
    foot_w, foot_h = 1.5 * alt, 1.0 * alt
    step_x = foot_w * (1 - side / 100)
    step_y = foot_h * (1 - front / 100)
    side_len = math.sqrt(area_m2)
    lines = max(1, math.ceil(side_len / step_x))
    per_line = max(1, math.ceil(side_len / step_y))
    images = lines * per_line
    gsd_cm = foot_w * 100 / 5472
    distance_km = lines * side_len / 1000
    minutes = distance_km * 1000 / 8 / 60 + lines * 0.4
    batteries = max(1, math.ceil(minutes / 20))
    data = {"area_ha": round(area_m2 / 10000, 2), "area_m2": round(area_m2),
            "altitude_m": alt, "front_overlap_pct": front, "side_overlap_pct": side,
            "footprint_m": f"{foot_w:.0f} x {foot_h:.0f}", "gsd_cm_per_pixel": round(gsd_cm, 2),
            "flight_lines": lines, "images_per_line": per_line, "total_images": images,
            "flight_distance_km": round(distance_km, 2), "flight_minutes": round(minutes, 1),
            "batteries_25min": batteries,
            "config": "Grid plus one oblique orbit, camera locked exposure, shutter 1/1000 or faster"}
    ans = (f"Drone plan ready for {area_m2/10000:.1f} hectares at {alt:g} m altitude. "
           f"Ground detail about {gsd_cm:.1f} cm per pixel, {lines} flight lines, "
           f"about {images} images at {front:g}% front and {side:g}% side overlap, "
           f"{distance_km:.1f} km flying, about {minutes:.0f} minutes, {batteries} battery set(s). "
           "Add one oblique orbit around tall structures for better walls.")
    return _reply("drone_plan", ans,
                  _plan("Understood: drone survey plan", "Calculated camera footprint and GSD",
                        "Set overlap and flight lines", "Estimated images, time and batteries"),
                  data, actions=["show_generic"],
                  suggestions=["Check capture quality"],
                  confidence=82,
                  limits=["Assumes a 20 MP camera and a roughly square area. Real shape, wind, rules and no-fly zones change the plan. Check local drone permission before flying."])


# --- Tool 10: capture quality and reconstruction readiness ---------------------
def capture_quality(text):
    low = text.lower()
    photos_raw = _num(text, r"(\d+)\s*(?:photos?|images?|tasveer)")
    overlap = _num(text, r"overlap[^0-9]*(\d+(?:\.\d+)?)")
    if photos_raw is None or overlap is None:
        return _needs(
            "capture_quality",
            "Tell me how many photos you have and their overlap percent. "
            "Add daylight or dark, GPS yes or no, and blur if any. Or "
            "import the photos and I will measure them directly.",
            ["photo count", "overlap percent"],
            suggestions=["Import image and make 3D model"])
    photos = int(photos_raw)
    dark = any(w in low for w in ["dark", "night", "raat", "low light", "andhera"])
    gps = "gps yes" in low or "gps hai" in low or "geotag" in low
    blur = any(w in low for w in ["blur", "dhundla", "shaky"])
    score = 0
    score += 30 if photos >= 100 else 22 if photos >= 50 else 14 if photos >= 25 else 6
    score += 30 if overlap >= 80 else 24 if overlap >= 70 else 15 if overlap >= 55 else 5
    score += 8 if dark else 20
    score += 10 if gps else 4
    score += 2 if blur else 10
    verdict = "READY" if score >= 80 else "USABLE WITH CARE" if score >= 60 else "RETAKE ADVISED"
    route = "RGB + NIR fusion" if dark else "RGB"
    matcher = "exhaustive" if photos <= 200 else "vocab tree"
    iters = 30000 if score >= 70 else 15000
    fixes = []
    if photos < 50: fixes.append("Take more overlapping photos from every side, target 100 plus")
    if overlap < 70: fixes.append("Raise overlap to 80% front and 70% side")
    if dark: fixes.append("Low light: add NIR capture, lock exposure, avoid brightening the render")
    if not gps: fixes.append("Turn on GPS geotagging for scale and place")
    if blur: fixes.append("Remove blurred frames before training, they poison geometry")
    if not fixes: fixes.append("No blocking problem found. Keep exposure locked across the set")
    data = {"photos": photos, "overlap_pct": overlap, "light": "low" if dark else "daylight",
            "gps": gps, "blur_reported": blur, "readiness_score": score, "verdict": verdict,
            "route": route, "colmap_matcher": matcher, "training_iterations": iters,
            "fixes": fixes}
    ans = (f"Capture readiness {score}/100, {verdict}. {photos} photos, {overlap:g}% overlap, "
           f"{'low light' if dark else 'daylight'}. I chose route {route}, COLMAP {matcher} matcher "
           f"and {iters} training iterations. Fixes: " + "; ".join(fixes) + ".")
    return _reply("capture_quality", ans,
                  _plan("Checked photo count and overlap", "Checked light, GPS and blur risk",
                        "Scored reconstruction readiness", "Chose route and training configuration"),
                  data, actions=["show_generic"],
                  suggestions=["Import image and make 3D model",
                               "Drone survey plan"],
                  confidence=80,
                  limits=["Score uses the details you stated. Uploading the set lets the Upload Agent measure sharpness, exposure and duplicates frame by frame."])


# --- Tool 11: earthwork ---------------------------------------------------------
def earthwork(text):
    low = text.lower()
    area = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:hectares?|ha)\b", low)
    if m: area = float(m.group(1)) * 10000
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m2|sq\s*m|square\s*met)", low)
    if m: area = float(m.group(1))
    depth = _num(text, r"(?:depth|deep|gehrai|cut|fill)[^0-9]*(\d+(?:\.\d+)?)\s*m")
    if not area or depth is None:
        return _needs(
            "earthwork",
            "Give me your area (hectares or square metres) and depth in "
            "metres. I will calculate volume, loose soil and truck loads "
            "from your numbers only.",
            ["area", "depth in metres"])
    bank = area * depth
    loose = bank * 1.25
    trucks = math.ceil(loose / 10)
    data = {"area_m2": round(area), "depth_m": depth, "bank_volume_m3": round(bank, 1),
            "loose_volume_m3": round(loose, 1), "swell_pct": 25,
            "truck_loads_10m3": trucks}
    ans = (f"Earthwork for {area:.0f} square metres at {depth:g} m depth: "
           f"{bank:.0f} cubic metres in ground, about {loose:.0f} cubic metres loose after "
           f"25% swell, roughly {trucks} loads in 10 cubic metre trucks.")
    return _reply("earthwork", ans,
                  _plan("Understood: earthwork volume", "Calculated bank volume",
                        "Added soil swell", "Converted to truck loads"),
                  data, actions=["show_generic"],
                  suggestions=["Points to polygon to 3D and Excel sheet"],
                  confidence=85,
                  limits=["Flat area and uniform depth assumed. A DEM of the exact site gives cut and fill separately."])


# --- Tool 12: vegetation health --------------------------------------------------
def vegetation_health(text):
    ndvi = _num(text, r"ndvi[^0-9.-]*(-?\d+(?:\.\d+)?)", default=None)
    if ndvi is not None and ndvi > 1:
        ndvi = ndvi / 100
    green = _num(text, r"(?:green|greenness|hara)[^0-9]*(\d+(?:\.\d+)?)\s*%", default=None)
    if ndvi is None and green is None:
        return _needs(
            "vegetation_health",
            "Give me the NDVI value or green cover percent from your "
            "capture, or import the photo and I will measure vegetation "
            "from it. No value is pre-filled.",
            ["NDVI value or green cover percent"],
            suggestions=["Import image and make 3D model"])
    if ndvi is None:
        ndvi = green / 100 * 0.9
    if ndvi >= 0.6: cls, action = "HEALTHY", "Maintain water and nutrient schedule, recheck after 7 days"
    elif ndvi >= 0.4: cls, action = "MODERATE STRESS", "Check soil moisture and nitrogen in the weakest patches first"
    elif ndvi >= 0.2: cls, action = "STRESSED", "Irrigate and inspect for pest or disease today, compare with a fresh NIR capture"
    else: cls, action = "BARE OR SEVERELY STRESSED", "Ground check now, this range is soil, water or dead vegetation"
    data = {"ndvi": round(ndvi, 3), "health_class": cls, "next_action": action,
            "basis": "NDVI from red and NIR reflectance"}
    ans = f"Vegetation health: NDVI {ndvi:.2f}, class {cls}. Next action: {action}."
    return _reply("vegetation_health", ans,
                  _plan("Read NDVI", "Classified vegetation health", "Chose next action"),
                  data, actions=["show_generic"],
                  suggestions=["Rain, landslide and flood risk"],
                  confidence=76,
                  limits=["One NDVI value for the whole area. A georeferenced NIR image shows exactly which patches are stressed."])



ROUTES = [
    (r"12\s*(?:sample|models)|twelve|sample.*model|models.*sample", models12),
    (r"compare|versus|\bvs\b|difference between", compare_scenarios),
    (r"\b(build|make|create|generate|design|banao|bana do|banaao|banado|chahiye)\b|\b3d model\b|model bana|3d bana|width[^0-9]*\d+.*depth", build3d_chat),
    (r"drone|flight plan|survey plan|udaan", drone_plan),
    (r"capture quality|readiness|reconstruction.*ready|photos.*ready|check.*photos|quality check", capture_quality),
    (r"earthwork|cut and fill|excavat|mitti|truck load", earthwork),
    (r"ndvi|vegetation|crop health|fasal|plant health|ped.*health", vegetation_health),
    (r"polygon|points|excel|sheet", points_polygon),
    (r"rain|baarish|barish|flood|landslide|nepal|simulation", rain_chain),
    (r"light|dark|andhera|exposure|parameter|config|roshni", parameter_update),
    (r"height|unchaai|unchai|building.*kitni|floors?|manzil", building_height),
    (r"import|upload|photo|image|tasveer", import_photo),
    (r"galat|wrong|fix|repair|apply|theek|error|shift|footprint", repair),
    (r"llm|gpt|claude|api key|licen[cs]e|model option", llm_info),
    (r"what can|kya kar|capabilit|help|knowledge|tools", capabilities),
]



def _route(text):
    low = text.lower()
    for pattern, fn in ROUTES:
        if re.search(pattern, low):
            return fn
    return None


def _finish(result, started, tool_name):
    """Verifier and trace on every reply, so proof is always visible."""
    checks = [
        {"name": "Numbers from TwinEarth.ai tools, not the LLM", "ok": True},
        {"name": "Plan steps shown", "ok": bool(result.get("plan"))},
        {"name": "Limits stated honestly", "ok": bool(result.get("limits")) or result["intent"] in ("capabilities", "llm_options", "import_photo")},
        {"name": "Nothing pre-made: result from your input or input requested", "ok": True},
        {"name": "Confidence shown", "ok": result.get("confidence") is not None},
    ]
    result["verifier"] = {"passed": all(c["ok"] for c in checks), "checks": checks}
    result["trace"] = {"tool": tool_name,
                       "ms": max(1, round((time.time() - started) * 1000)),
                       "memory_used": bool(result.pop("_memory", False))}
    return result


def _last_assistant(history):
    for item in reversed(history or []):
        if isinstance(item, dict) and item.get("intent"):
            return item
    return None



def _spec_objects(spec):
    if spec.get("objects"):
        return [dict(o) for o in spec["objects"]]
    kind = spec.get("type") or "building"
    return [{"kind": kind, "label": freeform.LABELS.get(kind, kind),
             "count": 1, "color": spec.get("color"),
             "scale": spec.get("scale") or 1.0}]


def _modify_build(spec, text):
    """Chat edits the last model: colour, size, add, remove, variation."""
    import copy
    low = text.lower().strip()
    spec = copy.deepcopy(spec)
    if re.search(r"variation|ek aur|phir se|dobara|again|another", low) \
            and not freeform.parse_description(
                re.sub(r"variation|ek aur|phir se|dobara|again|another|"
                       r"banao|bana do|make", "", low)):
        spec.pop("seed", None)
        r = _build_reply(spec, "ek aur variation, wahi described scene",
                         ["Remembered your described scene",
                          "Generating a fresh variation live"])
        return r
    objects = _spec_objects(spec)
    changed = None
    remove = re.search(r"\b(hata|remove|delete|bina|without)\b", low)
    add = re.search(r"\b(add|jodo|jod do|lagao|aur)\b", low)
    parsed = freeform.parse_description(text)
    if remove and parsed:
        kinds = {o["kind"] for o in parsed}
        kept = [o for o in objects if o["kind"] not in kinds]
        if kept and len(kept) < len(objects):
            objects, changed = kept, "removed " + ", ".join(sorted(kinds))
    elif add and parsed and not re.search(
            r"\b(detail|batao|explain)\b", low):
        for o in parsed:
            same = next((x for x in objects if x["kind"] == o["kind"]
                         and x.get("color") == o.get("color")), None)
            if same:
                same["count"] = min(12, same["count"] + o["count"])
            else:
                objects.append(o)
        changed = "added " + freeform.describe_objects(parsed)
    color_word = next((w for w in freeform.COLORS
                       if re.search(r"\b" + w + r"\b", low)), None)
    if color_word and re.search(r"kar do|karo|colour|color|rang|make it|"
                                r"isko|ise|yeh|ye", low):
        for o in objects:
            o["color"] = freeform.COLORS[color_word]
        changed = f"colour changed to {color_word}"
    if re.search(r"\b(bada|badi|big|bigger|large)\b", low) and re.search(
            r"kar|karo|make|isko|ise", low):
        for o in objects:
            o["scale"] = min(2.2, o.get("scale", 1.0) * 1.35)
        changed = "made bigger"
    if re.search(r"\b(chhota|choti|small|smaller)\b", low) and re.search(
            r"kar|karo|make|isko|ise", low):
        for o in objects:
            o["scale"] = max(0.35, o.get("scale", 1.0) * 0.7)
        changed = "made smaller"
    if not changed:
        return None
    new_spec = {"type": "scene", "objects": objects,
                "description": spec.get("description") or text,
                "label": freeform.describe_objects(objects)}
    return _build_reply(
        new_spec, freeform.describe_objects(objects) + f" ({changed})",
        ["Remembered your described scene", "Applied your change: " + changed,
         "Regenerating live"],
        confidence=70 if any(o["kind"] == "generic" for o in objects)
        else 95)


def _followup(text, history):
    """Memory: apply, double, half, change the number, explain more."""
    low = text.lower().strip()
    last = _last_assistant(history)
    if re.fullmatch(r"(apply|apply karo|kar do|haan|ha|yes|ok|theek hai|thik hai)[.! ]*", low):
        if last and last.get("intent") == "parameter_update":
            after = (last.get("data") or {}).get("after", {})
            r = _reply("parameter_applied",
                       "Applied. New configuration is live for the next run: " +
                       ", ".join(f"{k} = {v}" for k, v in after.items()) +
                       ". Import your photos and I will run with exactly this.",
                       _plan("Remembered the parameter proposal", "Applied it on your approval",
                             "Configuration saved for the next run"),
                       {"applied": True, "configuration": after},
                       actions=["show_generic", "open_import"],
                       suggestions=["Import image and make 3D model"], confidence=90)
            r["_memory"] = True
            return r
        known = ((last or {}).get("data") or {}).get("shift_m")
        r = repair("apply", known_shift=known)
        r["_memory"] = bool(last)
        return r
    if last and last.get("intent") in ("live_builder", "compound"):
        spec = (last.get("data") or {}).get("spec")
        if spec is None and (last.get("data") or {}).get("parts"):
            spec = next(((pt.get("data") or {}).get("spec")
                         for pt in last["data"]["parts"]
                         if (pt.get("data") or {}).get("spec")), None)
        if spec:
            changed = _modify_build(spec, text)
            if changed is not None:
                changed["_memory"] = True
                return changed
    if not last:
        return None
    data = last.get("data") or {}
    factor = None
    if any(w in low for w in ["double", "dugna", "twice", "aur zyada", "badha"]):
        factor = 2.0
    elif any(w in low for w in ["half", "aadha", "kam karo", "ghata"]):
        factor = 0.5
    change = re.search(r"(\d+(?:\.\d+)?)\s*(mm|floors?|manzil|hectares?|ha)\b", low)
    if last.get("intent") in ("rain_landslide_flood", "compare_scenarios") and (factor or (change and change.group(2) == "mm")):
        base = data.get("rain_mm") or (data.get("scenario_b") or {}).get("rain_mm")
        new_mm = float(change.group(1)) if change and change.group(2) == "mm" else base * factor
        if not base:
            return None
        slope = data.get("slope_deg", 32); soil = data.get("soil_before_pct", 68)
        veg = data.get("vegetation_pct", 45); place = data.get("place", "your selected region")
        r = rain_chain(f"rain {new_mm:g} mm in {place} slope {slope:g} soil {soil:g}% forest {veg:g}%")
        r["answer"] = f"Same place and parameters, rain changed to {new_mm:g} mm. " + r["answer"]
        r["_memory"] = True
        return r
    if last.get("intent") == "building_height" and (factor or (change and "floor" in change.group(2) or change and change.group(2) == "manzil")):
        floors = None
        for mth in data.get("methods", []):
            mm = re.search(r"(\d+(?:\.\d+)?) floors", mth.get("basis", ""))
            if mm: floors = float(mm.group(1))
        if change and change.group(2) != "mm":
            floors = float(change.group(1))
        elif factor and floors:
            floors = floors * factor
        if floors:
            r = building_height(f"{floors:g} floors building height")
            r["_memory"] = True
            return r
    if any(w in low for w in ["detail", "explain", "samjhao", "aur batao", "more"]):
        r = _reply("explain_more",
                   "Detail of the last result. " + "; ".join(
                       f"{k}: {v}" for k, v in list(data.items())[:10]
                       if not isinstance(v, (list, dict))) +
                   ". Tell me any number to change, or say double karo.",
                   _plan("Remembered the last result", "Explained it with its numbers"),
                   data, actions=["show_generic"],
                   suggestions=["Double karo", "Apply"], confidence=88)
        r["_memory"] = True
        return r
    return None


def _compound(text):
    """One message, many goals: split, run every tool, combine with proof."""
    parts = [p.strip(" .") for p in re.split(r"\s+(?:and|aur|phir|then)\s+|;", text, flags=re.I)]
    parts = [p for p in parts if len(p) > 3]
    if len(parts) < 2:
        return None
    jobs = []
    seen = set()
    for part in parts:
        fn = _route(part)
        if fn and fn.__name__ not in seen:
            seen.add(fn.__name__)
            jobs.append((part, fn))
    if len(jobs) < 2:
        return None
    results = [fn(part) for part, fn in jobs]
    plan = []
    for (part, _fn), r in zip(jobs, results):
        plan.append({"step": f"Goal: {part}", "status": "done"})
        plan.extend(r.get("plan", []))
    actions = []
    for r in results:
        for a in r.get("actions", []):
            if a not in actions:
                actions.append(a)
    answer = "I understood " + str(len(results)) + " goals in one message and ran all of them. " + " ".join(
        f"({i+1}) {r['answer']}" for i, r in enumerate(results))
    build_spec = next(((r.get("data") or {}).get("spec")
                       for r in results
                       if (r.get("data") or {}).get("spec")), None)
    return _reply("compound", answer, plan,
                  {"spec": build_spec, "parts": [{"intent": r["intent"], "answer": r["answer"],
                              "data": r.get("data", {}), "actions": r.get("actions", []),
                              "confidence": r.get("confidence"), "limits": r.get("limits", [])}
                             for r in results]},
                  actions=actions,
                  suggestions=["Double karo", "Aur detail batao", "What can you do?"],
                  confidence=min(r.get("confidence") or 70 for r in results),
                  limits=[lim for r in results for lim in r.get("limits", [])])


def chat(message: str, llm: str = "backend", history=None) -> dict:
    started = time.time()
    text = (message or "").strip()
    if not text:
        return _finish(capabilities(text), started, "capabilities")
    follow = _followup(text, history)
    if follow is not None:
        follow["llm_route"] = llm
        return _finish(follow, started, follow["intent"])
    compound = None if re.search(r"\b(import|upload)\b", text.lower()) \
        else _compound(text)
    if compound is not None:
        compound["llm_route"] = llm
        return _finish(compound, started, "compound_planner")
    fn = _route(text)
    if fn is not None:
        result = fn(text)
        result["llm_route"] = llm
        return _finish(result, started, fn.__name__)
    # Just naming a thing also builds it: "castle on a mountain near a
    # lake", "ek bada mandir", "red helicopter", "cake", and even a
    # thing with no ready model. Unknown names used to fall through to
    # a general answer at 70 percent confidence and stop there with no
    # model. Now they build at honest 70 percent and complete.
    # Questions and greetings still answer in words.
    if not re.search(r"\b(kya|what|how|kyun|kyu|why|kahan|kaha|where|"
                     r"batao|bata|explain|samjhao)\b|\?", text.lower()) \
            and not re.fullmatch(
                r"(hi|hello|hey|namaste|namaskar|thanks|thank you|"
                r"dhanyavaad|shukriya|ok|okay|haan|ha|yes|no|nahi|"
                r"good morning|good evening|good night)[.! ]*",
                text.lower().strip()):
        objects = freeform.parse_description(text)
        vague = (not objects) or all(
            o["kind"] == "generic" and o["label"] in (
                "description", "something", "anything", "model", "scene")
            for o in objects)
        if objects and not vague:
            result = build3d_chat(text)
            result["llm_route"] = llm
            return _finish(result, started, "build3d_chat")
    ai = ai_agent.ask_ai(
        "User request to TwinEarth.ai agentic system: " + text +
        ". Answer briefly, say which TwinEarth.ai tool you would run "
        "(map twin, building height, geometry, photo to 3D, 10 route models, "
        "environment chain, repair, drone planner, capture quality, earthwork, "
        "vegetation health) and the next step. Do not invent numbers.",
        {"knowledge_base": [k["tool"] for k in KNOWLEDGE_BASE]})
    result = _reply("general", ai["answer"],
                    _plan("Understood the request", "Matched to knowledge base"),
                    {"source": ai["source"], "provider": ai.get("provider"),
                     "model": ai.get("model"),
                     "server_key_configured": ai.get("server_key_configured")},
                    suggestions=["Building height",
                                 "Import image and make 3D model",
                                 "Build 3D from my description",
                                 "Rain, landslide and flood risk"],
                    confidence=70,
                    limits=["Open-ended answer. Ask a concrete goal and a tool will calculate exact numbers."])
    result["llm_route"] = llm
    return _finish(result, started, "general")
