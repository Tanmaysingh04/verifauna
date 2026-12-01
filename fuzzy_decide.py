import numpy as np
import skfuzzy as fuzz

X = np.linspace(0, 1, 101)
Y = np.linspace(0, 100, 101)
IN = {"low": fuzz.trapmf(X, [0, 0, .2, .45]), "medium": fuzz.trimf(X, [.25, .5, .75]),
      "high": fuzz.trapmf(X, [.55, .8, 1, 1])}
OUTSET = {"low": fuzz.trapmf(Y, [0, 0, 20, 45]), "medium": fuzz.trimf(Y, [30, 50, 70]),
          "high": fuzz.trapmf(Y, [55, 80, 100, 100])}

RULES = {
    "known": [
        ([("conf", "high"), ("margin", "high")], "high", "our model is sure and the runner-up is far behind"),
        ([("conf", "high"), ("agree", "high")], "high", "our model is sure and most frames say the same species"),
        ([("conf", "medium"), ("agree", "high")], "medium", "medium confidence, but the frames agree"),
        ([("conf", "medium"), ("margin", "medium")], "medium", "medium confidence with a clear-ish winner"),
        ([("conf", "low")], "low", "our model is not confident about any species"),
        ([("margin", "low"), ("agree", "low")], "low", "two species are close and the frames disagree"),
        ([("animal", "low")], "low", "MegaDetector found no clear animal"),
    ],
    "empty": [
        ([("animal", "low")], "high", "MegaDetector found no animal in any frame"),
        ([("animal", "medium")], "medium", "MegaDetector found only a weak animal box"),
        ([("animal", "high")], "low", "MegaDetector found an animal"),
    ],
}


def support(answer, x):
    agg, fired = np.zeros_like(Y), []
    for conds, out, why in RULES[answer]:
        w = min(float(fuzz.interp_membership(X, IN[term], x[name])) for name, term in conds)
        if w > 0:
            agg = np.fmax(agg, np.fmin(w, OUTSET[out]))
            fired.append((round(w, 2), why, out))
    return (float(fuzz.defuzz(Y, agg, "centroid")) if agg.any() else 0.0), fired


def decide(x, person=0.0, vehicle=0.0, unsure_below=50):
    if max(person, vehicle) >= 0.5 and max(person, vehicle) > x["animal"]:
        v = "person" if person >= vehicle else "vehicle"
        return {"verdict": v, "trust": round(100 * max(person, vehicle)), "support": {},
                "rules": [(round(max(person, vehicle), 2), f"MegaDetector found a {v}", "high")]}
    sup, rules = {}, []
    for a in RULES:
        sup[a], fired = support(a, x)
        rules += fired
    if sup["empty"] > sup["known"] and sup["empty"] >= 50:
        v, trust = "empty", sup["empty"]
    elif sup["known"] >= unsure_below:
        v, trust = "known", sup["known"]
    else:
        v, trust = "unsure", 100 - sup["known"]
    rules = sorted(set(rules), key=lambda r: (r[2] != "high", -r[0]))
    return {"verdict": v, "trust": round(trust), "support": {k: round(s) for k, s in sup.items()}, "rules": rules}
