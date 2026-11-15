"""Check native bucket LMDB loading without models, training or source writes."""

from scripts.data.vqa.pretrain.check_loading import main as check_loading


def main(argv=None):
    return check_loading(argv, default_config="data/vqa/configs/load.yaml", default_batches=32)


if __name__ == "__main__":
    raise SystemExit(main())
