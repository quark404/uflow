"""Declarative registrations for simple image-text sources."""


def sources(source_type, specialized):
    simple = {
        "vqav2": ("vqav2", {}),
        "gqa": ("gqa_balanced", {}),
        "textvqa": ("textvqa", {}),
        "aokvqa": ("aokvqa", {}),
        "refcoco": ("refcoco", {}),
        "nlvr2": ("nlvr2", {}),
        "robo2vlm": ("robo2vlm", {"format": "single_image_vqa_v1"}),
        "robovqa": ("robovqa", {"format": "reference_vqa"}),
        "robospatial": ("robospatial_home", {"format": "single_image_vqa_v1"}),
        "whatsup": ("whatsup", {}),
        "robopoint": ("robopoint", {}),
        "coco2014": ("coco2014", {"kinds": ("caption", "vqa")}),
        "blip3o_short_caption": ("blip3o_short_caption", {
            "kinds": ("caption",), "label": "BLIP3o Short Caption",
            "raw_sources": ("BLIP3o-Pretrain-Short-Caption",), "raw_reader": "tar_caption"}),
        "blip3o_long_caption": ("blip3o_long_caption", {
            "kinds": ("caption",), "label": "BLIP3o Long Caption",
            "raw_sources": ("BLIP3o-Pretrain-Long-Caption",), "raw_reader": "tar_caption"}),
        "journeydb": ("journeydb", {
            "kinds": ("caption",), "label": "BLIP3o JourneyDB",
            "raw_sources": ("BLIP3o-Pretrain-JourneyDB",), "raw_reader": "tar_caption"}),
        "pixelprose": ("pixelprose", {
            "kinds": ("caption",), "label": "PixelProse",
            "raw_sources": ("pixelprose_caption",), "raw_reader": "pixelprose"}),
        "blip3o_60k": ("blip3o_60k", {
            "kinds": ("caption",), "label": "BLIP3o-60k (downloaded subsets)",
            "raw_sources": ("blip3o_60k_media",), "raw_reader": "tar_caption"}),
        "allava": ("allava", {"kinds": ("caption",)}),
        "cambrian10m": ("cambrian10m", {"kinds": ("vqa", "caption")}),
        "coco_internvl": ("coco_internvl", {"kinds": ("caption",)}),
        "coco_karpathy": ("coco_karpathy", {"kinds": ("caption",)}),
        "cocorem": ("cocorem", {}),
        "cocotextv2": ("cocotextv2", {}),
        "cocotextv2_gpt4o": ("cocotextv2_gpt4o", {}),
        "okvqa": ("okvqa", {}),
        "tallyqa": ("tallyqa", {}),
    }
    order = (
        "sat", "infovqa", "vqav2", "gqa", "textvqa", "aokvqa", "refcoco", "nlvr2",
        "robo2vlm", "robovqa", "robospatial", "whatsup", "visualwebinstruct", "docmatix",
        "robopoint", "coco2014", "blip3o_short_caption", "blip3o_long_caption", "journeydb",
        "pixelprose", "blip3o_60k", "dalle3", "allava", "cambrian10m", "coco_internvl",
        "coco_karpathy", "cocorem", "cocotextv2", "cocotextv2_gpt4o", "okvqa", "tallyqa",
    )
    return {
        name: specialized[name].SOURCE if name in specialized
        else source_type(name, simple[name][0], **simple[name][1])
        for name in order
    }
