"""右示指 PIP の指定角度試験。OpenHands の形状データについては data/README.md を参照。"""

# FEBio の fs_variation は縁が bit 0、面内の微分が bit 1。
CONTACT_TANGENTS = ("standard", "rim", "interior", "full")

REFINEMENT_SUITES = (
    "insertion",
    "pressure",
    "refinement",
    "sections",
    "support",
    "profiles",
    "thickness",
    "volar_layers",
    "volar_grading",
    "dorsal_layers",
    "attachment_controls",
    "grids",
    "grading",
    "edges",
    "mounts",
    "directions",
    "fitting",
    "enthesis",
    "widths",
    "paired",
    "recess",
    "variation",
    "compression",
    "lengths",
    "fds_margin",
    "distortion",
    "precision",
    "precision_controls",
    "paired_layers",
    "paired_margin",
    "footprint_layers",
    "fdp_length",
    "paired_steps",
    "section_components",
)
SUITES = ("small", "cycle", "slip", "full", *REFINEMENT_SUITES)
