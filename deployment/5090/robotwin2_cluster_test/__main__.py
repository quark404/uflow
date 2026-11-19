"""Submit, monitor and report a RoboTwin evaluation campaign."""

import argparse
import csv
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import sys
import time

from evaluation.simulation.analysis.robotwin_report import write_report

from . import campaign, cluster, config, history
from .runtime import write_json


def prepare_results(directory, result_root):
    """Claim a new output directory, or reuse this campaign's live summary."""
    result_root.mkdir(parents=True, exist_ok=True)
    identity = dict(campaign=str(directory), checkpoint=config.CHECKPOINT,
                    checkpoint_sha256=config.CHECKPOINT_SHA256, image_digest=config.IMAGE_DIGEST)
    manifest = result_root / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError('result directory belongs to a different campaign or checkpoint')
    else:
        if any(result_root.iterdir()):
            raise ValueError('result directory contains historical outputs; choose a new directory')
        # Exclusive creation claims ownership without touching historical files.
        with manifest.open('x') as out:
            json.dump(identity, out, indent=2)
            out.write('\n')


def write_results(result_root, report):
    """Export the ledger report; never infer results from launcher logs."""
    with (result_root / '.report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_json(result_root / 'summary.json', report)
        write_report(result_root / 'summary.json', result_root / 'summary.md', overwrite=True)
        temporary = result_root / 'tasks.csv.tmp'
        fields = ['mode', 'task', 'target', 'completed', 'successes', 'success_rate',
                  'reserved', 'blocked', 'invalid_seeds', 'retired_errors', 'needs_screening']
        with temporary.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            for key, row in report['groups'].items():
                mode, task = key.split('/')
                writer.writerow(dict(mode=mode, task=task, **row))
        temporary.replace(result_root / 'tasks.csv')


def bootstrap(directory, api):
    if not config.IMPORT_HISTORY:
        from evaluation.simulation.scripts.robotwin2_suite import ROBOTWIN_TASKS
        ledger = campaign.Ledger(directory / 'state.sqlite3')
        ledger.initialize([(mode, task) for mode in ('demo_clean', 'demo_randomized')
                           for task in ROBOTWIN_TASKS],
                          config.CHECKPOINT_SHA256 or config.CHECKPOINT, target=10)
        return ledger
    history_file = directory / 'history.json'
    if not history_file.exists():
        result = history.audit(api)
        with history_file.open('x') as out:
            json.dump(result, out, indent=2)
    history_data = json.loads(history_file.read_text())
    ledger = campaign.Ledger(directory / 'state.sqlite3')
    ledger.import_history(history_data['rows'], campaign.digest(history_file), target=10)
    return ledger


def load_inputs(directory, ledger):
    if config.IMPORT_HISTORY and config.REPLACEMENTS.exists():
        manifest = json.loads(config.REPLACEMENTS.read_text())
        sources = {row['cache']: row['screen_source'] for row in manifest['replacements']}
        for path, source in sources.items():
            if campaign.digest(path) != manifest['cache_sha256'][path]:
                raise ValueError('replacement cache changed')
            campaign.import_cache(ledger, directory, path, source)
    # Screening outputs and any explicitly registered full cache are reusable.
    for path in sorted(directory.glob('screening/*/*/prepared_seeds.json')):
        campaign.import_cache(ledger, directory, path, path.parents[1] / 'source')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group()
    model.add_argument('--model', choices=config.MODELS, help='resume an existing named campaign')
    model.add_argument('--checkpoint', type=Path, help='published checkpoint in your bucket')
    parser.add_argument('--run-name', help='unique campaign name for --checkpoint')
    parser.add_argument('--queue', '--cluster', choices=config.QUEUES, default='project-5090-horizon-labs-aidc')
    parser.add_argument('--gpus', type=int, default=1, help='maximum concurrent GPU jobs')
    parser.add_argument('--directory', type=Path, help='reuse this campaign, never reset it')
    parser.add_argument('--result-root', type=Path,
                        help='result directory; new checkpoints default to evaluation/.result/robotwin2/<run-name>')
    parser.add_argument('--episodes', type=int, help='explicitly extend each task/mode quota, up to 100')
    parser.add_argument('--cache', type=Path, help='optionally register an additional prepared seed cache')
    parser.add_argument('--screen-source', type=Path, help='frozen source used to create --cache')
    parser.add_argument('--plan', action='store_true', help='audit and show pending counts; do not screen or submit')
    parser.add_argument('--status', action='store_true', help='read local ledger and export results; no cluster access')
    parser.add_argument('--once', action='store_true', help='one submit/reconcile cycle instead of monitoring')
    parser.add_argument('--interval', type=int, default=120)
    args = parser.parse_args()
    if args.checkpoint:
        bucket = Path('/horizon-bucket/robot_lab/users/yaoting.huang-labs')
        args.checkpoint = args.checkpoint.resolve()
        if not args.checkpoint.is_relative_to(bucket):
            parser.error('--checkpoint must be a published object in your bucket')
        if not args.run_name or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_name):
            parser.error('--checkpoint requires a simple unique --run-name')
        selected = dict(directory=config.DATA / 'robotwin2-campaigns' / args.run_name,
                        result_root=config.RESULT_ROOT.parent / args.run_name,
                        cache=config.FIXED_SEEDS, screen_source=config.SEED_SOURCE)
    else:
        if args.run_name:
            parser.error('--run-name requires --checkpoint')
        selected = config.MODELS[args.model] if args.model else dict(directory=config.CAMPAIGN,
                                                                   result_root=config.RESULT_ROOT)
    args.directory = args.directory or selected['directory']
    args.result_root = args.result_root or selected['result_root']
    if args.cache is None and args.screen_source is None:
        args.cache = selected.get('cache')
        args.screen_source = selected.get('screen_source')
    if not 1 <= args.gpus <= 1000 or args.interval < 10:
        parser.error('gpus must be in 1..1000 and interval >=10 seconds')
    if args.episodes is not None and not 10 <= args.episodes <= 100:
        parser.error('episodes must be in 10..100; the default remains the existing quota')
    if (args.cache is None) != (args.screen_source is None):
        parser.error('--cache and --screen-source must be supplied together')
    directory = args.directory.resolve()
    if directory.is_relative_to(config.ROOT) or directory.is_relative_to('/horizon-bucket'):
        parser.error('campaign state must be outside the repository and bucket')
    if args.checkpoint and directory.parent != (config.DATA / 'robotwin2-campaigns').resolve():
        parser.error('new checkpoint campaigns must be direct children of the standard campaign directory')
    from evaluation.outputs import writable_output_path
    args.result_root = writable_output_path(args.result_root)
    return args


def main():
    args = parse_args()
    if args.model:
        config.select_model(args.model)
    elif args.checkpoint:
        config.select_checkpoint(args.checkpoint)
        if not args.status and not args.checkpoint.is_file():
            raise FileNotFoundError(f'published checkpoint not found: {args.checkpoint}')
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    for key in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        os.environ.pop(key, None)
    directory = args.directory.resolve()
    prepare_results(directory, args.result_root)
    if args.status:
        ledger = campaign.Ledger(directory / 'state.sqlite3')
        try:
            report = ledger.report()
            write_results(args.result_root, report)
            print(json.dumps(report, indent=2))
        finally:
            ledger.close()
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        api = cluster.manager()
        ledger = bootstrap(directory, api)
        try:
            if args.episodes is not None:
                ledger.set_target(args.episodes)
            load_inputs(directory, ledger)
            if args.cache:
                campaign.import_cache(ledger, directory, args.cache, args.screen_source)
            while True:
                # Serialize auditing and reservations, not unrelated campaigns' wait time.
                with (config.DATA / '.robotwin2-controller.lock').open('a') as global_lock:
                    fcntl.flock(global_lock, fcntl.LOCK_EX)
                    cluster.check_jobs(api, directory)
                    active = cluster.sync(api, directory, ledger)
                    report = ledger.report()
                    pending = ledger.pending()
                    summary = {k: v for k, v in report.items() if k != 'groups'}
                    summary.update(queue=args.queue, gpu_limit=args.gpus, active_gpus=active,
                                   eligible=len(pending), workers_per_gpu=config.WORKERS_BY_QUEUE[args.queue])
                    write_json(directory / 'summary.json', report)
                    write_results(args.result_root, report)
                    write_json(directory / 'controller_status.json', dict(status='monitoring', **summary,
                                                                         updated_at=time.time()))
                    print(json.dumps(summary), flush=True)
                    if args.plan or report['completed'] == report['planned']:
                        return 0
                    if report['blocked'] and not active and not pending:
                        raise RuntimeError('unknown execution errors require investigation; no unchanged retries')
                    if not active and not pending and report['needs_screening'] and not report['blocked']:
                        raise RuntimeError('prepared seeds are insufficient; automatic screening is disabled')
                    if pending and active < args.gpus:
                        cluster.submit(api, directory, ledger, args.queue, args.gpus-active, pending)
                    if args.once:
                        return 0
                time.sleep(args.interval)
        except BaseException as error:
            write_json(directory / 'controller_status.json',
                       dict(status='controller_error', error_type=type(error).__name__, updated_at=time.time()))
            raise
        finally:
            ledger.close()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        # Do not print SDK exceptions containing signed log URLs or credentials.
        print(json.dumps({'status': 'controller_error', 'type': type(error).__name__,
                          'message': str(error) if isinstance(error, (ValueError, RuntimeError, FileExistsError,
                                                                    BlockingIOError)) else 'external operation failed'}),
              file=sys.stderr, flush=True)
        sys.exit(1)
