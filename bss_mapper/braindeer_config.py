"""Local installation paths for BrainDeer screenshots (see ``bss_mapper.braindeer``).

Adjust these to your machine: the BrainDeer repository (with its own ``.venv``),
the template shown as background and, optionally, anatomical masks (NIfTI) shown
as surfaces / outlines in the screenshots (``MASKS = []`` for none).
"""

from pathlib import Path

BRAINDEER_PATH = Path("/path/to/BrainDeer")
TEMPLATE = "/path/to/leaddbs/templates/space/MNI152NLin2009bAsym/t1.nii"
MASKS: list[str] = [
    # e.g. "/path/to/leaddbs/templates/space/MNI152NLin2009bAsym/atlases/DISTAL Minimal (Ewert 2017)/rh/STN.nii.gz",
    # e.g. "/path/to/leaddbs/templates/space/MNI152NLin2009bAsym/atlases/DISTAL Minimal (Ewert 2017)/lh/STN.nii.gz",
]

# BrainDeer runs in its own environment
BRAINDEER_PYTHON = BRAINDEER_PATH / ".venv" / "bin" / "python"
