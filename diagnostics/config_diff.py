"""Diff the resolved configs (src/resolved_config.py) of two commits for one input config.

    python diagnostics/config_diff.py CONFIG [BASE] [HEAD]     # or: make config-diff CONFIG=... BASE=...

BASE defaults to origin/main and HEAD to `.`, the working tree. The same CONFIG
file is resolved by each commit's own code, so the diff shows what changed in
the defaults and in load_config, not in the config file. No output: nothing
changed. CPU only; needs the packages load_config imports.
"""

import argparse
import difflib
import os
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolved(ref, config):
    """The resolved config as text, by the code at `ref` ('.': the working tree)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = REPO_ROOT
        if ref != '.':
            root, archive = os.path.join(tmp, 'tree'), os.path.join(tmp, 'src.tar')
            subprocess.run(['git', '-C', REPO_ROOT, 'archive', '-o', archive, ref, 'src'], check=True)
            with tarfile.open(archive) as t:
                t.extractall(root, filter='data')
        script = os.path.join(root, 'src', 'resolved_config.py')
        if not os.path.exists(script):
            sys.exit(f'{ref} has no src/resolved_config.py: it is older than the resolved config')
        run = subprocess.run([sys.executable, script, os.path.abspath(config)], cwd=root, text=True,
                             stdout=subprocess.PIPE)
        if run.returncode:
            sys.exit(f'{ref}: could not resolve {config}')
        return run.stdout


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('base', nargs='?', default='origin/main')
    ap.add_argument('head', nargs='?', default='.')
    args = ap.parse_args(argv)
    a, b = (resolved(ref, args.config).splitlines(keepends=True) for ref in (args.base, args.head))
    sys.stdout.writelines(difflib.unified_diff(a, b, args.base, args.head, n=0))


if __name__ == '__main__':
    main()
