"""Small command-line interface for a persistent JSONL layer recipe."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .editor import Editor, replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    verbs = parser.add_subparsers(dest='command', required=True)
    for name in ('init', 'apply', 'replay'):
        sub = verbs.add_parser(name)
        sub.add_argument('recipe', type=Path)
        if name == 'init':
            sub.add_argument('base', type=Path)
        elif name == 'apply':
            sub.add_argument('tool')
            sub.add_argument('settings', nargs='?', default='{}', help='JSON object')
        else:
            sub.add_argument('output', type=Path)
    a = parser.parse_args()
    try:
        if a.command == 'init':
            editor = Editor(a.base, a.recipe)
        elif a.command == 'apply':
            editor = replay(a.recipe)
            editor.recipe = a.recipe.resolve()
            editor.apply(a.tool, **json.loads(a.settings))
        else:
            editor = replay(a.recipe, a.output)
        print(json.dumps(editor.rows[-1], sort_keys=True))
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f'{type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    main()
