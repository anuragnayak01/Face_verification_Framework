"""Editor versions and cache keys, shared by the generation (03/04) and scoring (06) scripts."""
from common.cache import make_key

VERSIONS = {"sam": "sam_ffhq_aging.v3_aligned_single", "fading": "fading.v1"}


def edit_key(editor: str, image_id: str, target_age) -> str:
    return make_key(image_id, int(round(float(target_age))), VERSIONS[editor])
