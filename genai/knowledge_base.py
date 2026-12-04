"""
knowledge_base.py
------------------
Structured manufacturing-domain knowledge used to (a) ground the GenAI
prompts with real engineering facts instead of letting the LLM hallucinate,
and (b) act as an offline fallback so the "Generative AI Integration Layer"
still produces sensible, deterministic output when no LLM API key is
configured (important for a reliable classroom/viva demo).
"""

DEFECT_KNOWLEDGE = {
    "crack": {
        "description": "A linear fracture in the part surface or body, often propagating from a stress "
                        "concentration point.",
        "likely_root_causes": [
            "Excessive residual stress from rapid or uneven cooling during casting/forging",
            "Material fatigue from cyclic mechanical loading beyond design limits",
            "Presence of internal voids or inclusions acting as crack initiation sites",
            "Incorrect heat-treatment temperature/time profile causing embrittlement",
        ],
        "corrective_actions": [
            "Quarantine the batch and perform dye-penetrant / ultrasonic testing on adjacent parts",
            "Review and adjust the cooling-rate profile in the casting/forging process",
            "Audit heat-treatment furnace calibration and cycle logs for the batch",
            "Escalate to design review if the crack originates at a known stress-riser geometry",
        ],
        "severity_guidance": "Cracks are structural defects — even small ones typically warrant "
                              "rejection rather than rework, especially on load-bearing parts.",
    },
    "dent": {
        "description": "A localized plastic deformation/indentation on the surface, without material "
                        "loss.",
        "likely_root_causes": [
            "Mishandling or impact during transport/conveyor transfer between stations",
            "Improper fixture clamping pressure during machining",
            "Parts colliding in bulk storage bins before inspection",
            "Tooling misalignment during a forming/stamping operation",
        ],
        "corrective_actions": [
            "Inspect and pad conveyor transfer points and storage bins",
            "Re-calibrate fixture clamping force / stamping die alignment",
            "Retrain handling personnel on part-specific handling procedure",
            "If within tolerance, assess for cosmetic rework; else reject",
        ],
        "severity_guidance": "Shallow dents on non-critical surfaces may be cosmetic; dents near "
                              "mating/sealing surfaces materially affect fit and should be rejected.",
    },
    "rust": {
        "description": "Oxidation/corrosion appearing as reddish-brown surface blotches.",
        "likely_root_causes": [
            "Inadequate anti-corrosion coating or coating applied outside spec thickness",
            "High-humidity storage conditions prior to assembly",
            "Condensation from temperature cycling in the warehouse",
            "Contamination of coolant/machining fluid with excess water content",
        ],
        "corrective_actions": [
            "Audit protective coating/oil application process and thickness verification",
            "Improve warehouse humidity control (dehumidifiers, sealed packaging)",
            "Inspect machining fluid concentration and replace if contaminated",
            "Re-coat affected parts if corrosion is superficial; scrap if pitting is present",
        ],
        "severity_guidance": "Surface rust without pitting is often reworkable via re-coating; deep "
                              "pitting compromises structural integrity and should be rejected.",
    },
    "scratch": {
        "description": "A shallow linear abrasion mark on the surface finish.",
        "likely_root_causes": [
            "Abrasive contact during conveyor transport or bin picking",
            "Worn or misaligned tooling leaving drag marks during finishing",
            "Debris/swarf trapped between the part and fixture during clamping",
            "Improper packaging leading to part-on-part contact",
        ],
        "corrective_actions": [
            "Add protective liners at conveyor and storage contact points",
            "Inspect and replace worn finishing tool inserts",
            "Implement a fixture-cleaning step before clamping",
            "Re-polish if within cosmetic tolerance; otherwise flag for rework",
        ],
        "severity_guidance": "Cosmetic scratches on non-functional surfaces are usually low risk; "
                              "scratches on sealing/bearing surfaces can compromise function.",
    },
    "normal": {
        "description": "No defect detected; part meets visual quality standards.",
        "likely_root_causes": [],
        "corrective_actions": ["No action required — part cleared for the next assembly stage."],
        "severity_guidance": "N/A",
    },
    # Generic binary "defective" entry — used with the real Kaggle casting dataset,
    # which only labels images as ok/defective without a specific sub-type.
    # Root causes below are the standard casting-defect categories (blow holes,
    # shrinkage, sand inclusion, mould shift, cold shut, porosity) that a submersible
    # pump impeller casting line would typically see.
    "defective": {
        "description": "A visually detected casting defect (unspecified sub-type — the "
                        "source dataset provides only a binary ok/defective label).",
        "likely_root_causes": [
            "Blow holes / gas porosity from trapped air or moisture in the mould",
            "Shrinkage cavity from insufficient feeding during solidification",
            "Sand inclusion or mould-material contamination in the melt",
            "Mould shift / core misalignment causing dimensional/surface irregularity",
            "Cold shut from premature metal solidification during pouring",
            "Incorrect pouring temperature or pouring rate",
        ],
        "corrective_actions": [
            "Quarantine the batch and cross-check with X-ray/dye-penetrant testing if available",
            "Audit mould venting and moisture content of the sand/mould material",
            "Review gating and riser design for adequate feeding during solidification",
            "Verify pouring temperature and pouring rate against the process spec",
            "Inspect mould alignment and core-setting procedure for the batch",
        ],
        "severity_guidance": "Since sub-type isn't identified, treat any 'defective' "
                              "classification as requiring manual visual confirmation before "
                              "disposition; casting porosity/cavities are rarely reworkable.",
    },
}

PART_CONTEXT = {
    "gear": "Gears transmit torque via meshing teeth; surface or root-fillet defects concentrate "
            "stress at the tooth root and can precipitate tooth breakage under load.",
    "brake_disc": "Brake discs are safety-critical friction surfaces; defects can cause uneven "
                  "braking force, vibration (judder), or reduced thermal fatigue life.",
    "piston": "Pistons operate under high thermal and pressure cycling inside the cylinder bore; "
              "surface defects can lead to blow-by, scoring of the cylinder wall, or seizure.",
    "engine_block": "The engine block is the structural housing for the powertrain; defects can "
                     "compromise coolant/oil gallery sealing or structural rigidity.",
    "impeller": "Submersible pump impellers are precision-cast rotating components; casting "
                "defects (porosity, shrinkage, inclusions) can cause imbalance, reduced pump "
                "efficiency, or premature failure under continuous rotation.",
}


def get_defect_info(defect_type: str) -> dict:
    return DEFECT_KNOWLEDGE.get(defect_type, DEFECT_KNOWLEDGE["normal"])


def get_part_context(part_type: str) -> str:
    return PART_CONTEXT.get(part_type, "General automobile component.")
