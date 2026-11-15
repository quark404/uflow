"""Write the shared, primitive-only image/text LMDB layout."""

import pickle

import lmdb

from juice.dataloader.vqa.adapters.lmdb_vqa import COMPONENTS
from juice.dataloader.common.lmdb_reader import unpack


class Writer:
    def __init__(self, directory, metadata_directory=None, image_sync=True, map_size=1 << 40):
        self.environments, self.transactions = {}, {}
        self.image_sync = image_sync
        try:
            for component in COMPONENTS:
                location = (metadata_directory if metadata_directory is not None and component != "image"
                            else directory) / component
                location.mkdir(parents=True)
                synchronized = component != "image" or image_sync
                self.environments[component] = lmdb.open(
                    str(location), map_size=map_size, subdir=True, sync=synchronized, metasync=synchronized)
            self.begin()
        except BaseException:
            self.close()
            raise

    def begin(self):
        self.transactions = {name: environment.begin(write=True) for name, environment in self.environments.items()}

    def get(self, component, key):
        payload = self.transactions[component].get(key.encode())
        return None if payload is None else unpack(payload)

    def put(self, component, key, value, *, overwrite=False, append=False):
        if not self.transactions[component].put(key.encode(), pickle.dumps(value, protocol=4),
                                                overwrite=overwrite, append=append):
            raise ValueError(f"duplicate output key: {component}/{key}")

    def delete(self, component, key):
        return self.transactions[component].delete(key.encode())

    def commit(self):
        for transaction in self.transactions.values():
            transaction.commit()
        self.transactions.clear()
        self.begin()

    def close(self):
        for transaction in self.transactions.values():
            transaction.abort()
        self.transactions.clear()
        try:
            if not self.image_sync and "image" in self.environments:
                self.environments["image"].sync(True)
        finally:
            for environment in self.environments.values():
                environment.close()
            self.environments.clear()
