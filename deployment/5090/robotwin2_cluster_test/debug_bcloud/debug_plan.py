"""Failure cases selected from the AIDC four-worker run, never benchmark receipts."""

CONTROL_INSTRUCTION = "Click the compact tabletop bell's <top center> using the left arm"
NORMALIZED_INSTRUCTION = CONTROL_INSTRUCTION.replace('<', '').replace('>', '')
CASE_OFFSETS = (
    (('dump_bin_bigbin', 6), ('put_object_cabinet', 1)),
    (('place_bread_skillet', 4), ('open_microwave', 7)),
    (('click_bell', 8), ('place_object_basket', 1)),
    (('blocks_ranking_rgb', 4), ('place_mouse_pad', 0)),
)


def build_cases(cache):
    shards = []
    for items in CASE_OFFSETS:
        jobs = []
        for task, offset in items:
            seeds = cache['tasks'][f'demo_clean/{task}']
            if isinstance(seeds, dict):
                seeds = seeds['seeds']
            jobs.append({'mode': 'demo_clean', 'task': task, 'offset': offset, 'seed': seeds[offset]})
        shards.append(jobs)
    return shards
