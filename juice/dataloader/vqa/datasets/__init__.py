"""Dataset-owned readers; locations, partitions and sampling weights stay external."""

from juice.dataloader.vqa.dalle3 import source as dalle3
from juice.dataloader.vqa.docmatix import source as docmatix
from juice.dataloader.vqa.infovqa import source as infovqa
from juice.dataloader.vqa.registry import sources
from juice.dataloader.vqa.sat import source as sat
from juice.dataloader.vqa.visualwebinstruct import source as visualwebinstruct
from juice.dataloader.vqa.datasets.base import VQASource


SPECIALIZED = {module.SOURCE.name: module for module in (sat, infovqa, visualwebinstruct, docmatix, dalle3)}
SOURCES = sources(VQASource, SPECIALIZED)
SOURCE_MODULES = {name: SPECIALIZED[name].__name__ if name in SPECIALIZED else "juice.dataloader.vqa.registry"
                  for name in SOURCES}
RAW_SOURCES = {name: source for source in SOURCES.values() for name in source.raw_sources}
BY_SOURCE = {source.source: source for source in SOURCES.values()}


def get_source(name):
    return SOURCES[name]
