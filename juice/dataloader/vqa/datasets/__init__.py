"""Dataset-owned readers; locations, partitions and sampling weights stay external."""

from juice.dataloader.vqa.allava import source as allava
from juice.dataloader.vqa.aokvqa import source as aokvqa
from juice.dataloader.vqa.blip3o import (
    instruct_60k as blip3o_60k, long_caption as blip3o_long_caption,
    short_caption as blip3o_short_caption,
)
from juice.dataloader.vqa.cambrian10m import source as cambrian10m
from juice.dataloader.vqa.coco2014 import source as coco2014
from juice.dataloader.vqa.coco_internvl import source as coco_internvl
from juice.dataloader.vqa.coco_karpathy import source as coco_karpathy
from juice.dataloader.vqa.cocorem import source as cocorem
from juice.dataloader.vqa.cocotextv2 import source as cocotextv2, gpt4o as cocotextv2_gpt4o
from juice.dataloader.vqa.dalle3 import source as dalle3
from juice.dataloader.vqa.docmatix import source as docmatix
from juice.dataloader.vqa.gqa import source as gqa
from juice.dataloader.vqa.infovqa import source as infovqa
from juice.dataloader.vqa.journeydb import source as journeydb
from juice.dataloader.vqa.nlvr2 import source as nlvr2
from juice.dataloader.vqa.okvqa import source as okvqa
from juice.dataloader.vqa.pixelprose import source as pixelprose
from juice.dataloader.vqa.refcoco import source as refcoco
from juice.dataloader.vqa.robo2vlm import source as robo2vlm
from juice.dataloader.vqa.robopoint import source as robopoint
from juice.dataloader.vqa.robospatial import source as robospatial
from juice.dataloader.vqa.robovqa import source as robovqa
from juice.dataloader.vqa.sat import source as sat
from juice.dataloader.vqa.textvqa import source as textvqa
from juice.dataloader.vqa.tallyqa import source as tallyqa
from juice.dataloader.vqa.visualwebinstruct import source as visualwebinstruct
from juice.dataloader.vqa.vqav2 import source as vqav2
from juice.dataloader.vqa.whatsup import source as whatsup


MODULES = (
    sat, infovqa, vqav2, gqa, textvqa, aokvqa, refcoco, nlvr2, robo2vlm,
    robovqa, robospatial, whatsup, visualwebinstruct, docmatix, robopoint, coco2014,
    blip3o_short_caption, blip3o_long_caption, journeydb, pixelprose,
    blip3o_60k, dalle3, allava, cambrian10m,
    coco_internvl, coco_karpathy, cocorem, cocotextv2, cocotextv2_gpt4o, okvqa, tallyqa,
)
SOURCES = {module.SOURCE.name: module.SOURCE for module in MODULES}
SOURCE_MODULES = {module.SOURCE.name: module.__name__ for module in MODULES}
RAW_SOURCES = {name: source for source in SOURCES.values() for name in source.raw_sources}
BY_SOURCE = {source.source: source for source in SOURCES.values()}


def get_source(name):
    return SOURCES[name]
