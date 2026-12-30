"""The config defaults of every backend against the frozen file."""

import difflib

import resolved_config
import resolved_golden


def test_defaults_match_the_frozen_file():
    with open(resolved_golden.PATH) as f:
        want = f.read().splitlines()[1:]
    got = resolved_config.to_yaml(resolved_golden.build()).splitlines()
    diff = '\n'.join(difflib.unified_diff(want, got, 'frozen', 'now', n=0, lineterm=''))
    assert not diff, ('config defaults changed. If intended, run python tests/golden/resolved_golden.py '
                      'and explain it in the PR:\n' + diff)
