"""Check native bucket LMDB loading without models, training or source writes."""

from data.juice_pretrain_vqa.check_loading import main as check_loading


def main(argv=None):
    return check_loading(argv, default_config="data/bucket_vqa_lmdb/load_joint.yaml", default_batches=32)


if __name__ == "__main__":
    raise SystemExit(main())
