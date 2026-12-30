"""The tests must not depend on feature sets that someone trained on this computer."""
import os

os.environ["AIMD_OWN_SETS"] = "no-own-sets-in-tests"
