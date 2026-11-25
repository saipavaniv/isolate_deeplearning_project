# Beyond measuring: three "reasoning" features

All three sit on top of the measurements and never change them. The colony count and the inner/outer
zone circles (with overlap and plate-edge handling) are exactly as before.

## 1. Resistance-mechanism prediction (ESBL / AmpC / carbapenemase)
A microbiologist reads the whole antibiogram, not one zone at a time, to infer *why* a strain is resistant.
The app does the same from the zones **it measured itself from the photo** (measurement error included),
with an explanation (the 3 zones that drove the decision).

Validated on 222 clinical plates with lab-confirmed mechanisms (5x repeated 5-fold cross-validation, plus the
fixed held-out split used everywhere else). Compared with the screening rule a lab applies by hand:

| mechanism | positives | hand screening rule (sens / spec) | this model (sens / spec) | AUC (CV / held-out) |
|---|---|---|---|---|
| ESBL | 111 / 215 | 1.00 / 0.80 (3rd-gen cephalosporin screen) | **1.00 / 0.95** | 0.994 / 0.963 |
| AmpC | 31 / 203 | 0.36 / 0.97 (simple cefoxitin screen) | **0.90 / 0.99** | 0.997 / 0.992 |
| Carbapenemase | 20 / 222 | 1.00 / 0.93 (meropenem < 28 mm screen) | **1.00 / 0.98** | 0.992 / 0.994 |

The model never misses more than the hand rule does, and cuts false alarms
(each one triggers a confirmatory test) by about 75 % (ESBL) and 70 % (carbapenemase).
Honest limits: 20 carbapenemase plates is small; the lab partly derived its labels from these zone patterns,
so the model learns expert interpretation and does not discover new biology. Decision support only.

## 2. Calibrated probabilities instead of a hard S / I / R
Each call comes with P(S), P(I) and P(R), computed from this system's own measured error (fitted on training plates,
checked on 1,394 held-out test disks, each scored at 5 breakpoint levels):
- when it says >= 90 % sure (91 % of readings) it is right **99.2 %** of the time
- the remaining 9 % are flagged "borderline, confirm"; those really are the hard ones (74 % accuracy)
- probabilities are calibrated (predicted 0.99 -> observed 0.99; predicted 0.29 -> observed 0.36)
- Brier score 0.023 vs 0.031 for a hard call (25 % better)

## 3. Zone-shape reasoning
Every zone is measured along 72 directions, so its shape is known, not just its size.
- **D-zone** (clindamycin zone flattened next to erythromycin -> inducible MLSb resistance, report clindamycin R)
- **Keyhole / synergy** (cephalosporin zone stretched towards amoxicillin-clavulanate -> ESBL phenotype)
- **Irregular zone** (swarming, mixed culture or uneven lawn -> check before reporting)
- the clear corridor between every pair of neighbouring disks is measured (bridged zones, lawn gap in mm)

Honest status: the detectors pass synthetic tests (D-shape and keyhole detected, no false findings on controls).
On the 222 scanner plates the keyhole signal does **not** separate ESBL (AUC 0.35): their disks sit 31 mm apart,
too far for synergy to show (double-disk synergy tests use about 20-25 mm). D-test plates (staphylococci) are not
in the dataset. Both findings need plates set up for those tests before they can be clinically validated.

## Use
```bat
python ml\predict.py kb plate.jpg --antibiotics "1=CRO,2=AMC,3=MEM,4=FOX" --species "E. coli"
python ml\mech_train.py      (retrain / re-validate; measures all plates first, about 8 min)
```
Files: `runs\reasoning\mechanism_model.json`, `error_model.json`, `breakpoints.json`, `report.json`.
