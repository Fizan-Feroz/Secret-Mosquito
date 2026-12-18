"""Max-pool Perch features for the validation split (needed for ATC). Reuses embed_variants.run_split."""
from embed_perch import make_session
from embed_variants import run_split

run_split(make_session(), "Validation")
