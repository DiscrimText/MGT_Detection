#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path

TOKEN_BUFFER_LIMIT = 40000


def write_single_line(input_file):
    """Flatten tokenized lines, preserving the inherited batching rule."""
    token_path = Path(input_file)
    if token_path.suffix != '.tokens':
        raise ValueError(f'Expected a .tokens file: {token_path}')

    lines_path = token_path.with_suffix('.lines')
    # Support legacy callers that initially supply a tokenized .tokens file.
    # Once .lines exists, use it as the canonical input for repeatable runs.
    if not lines_path.exists():
        shutil.copyfile(token_path, lines_path)

    temporary = token_path.with_name(token_path.name + '.tmp')
    try:
        with lines_path.open('r', encoding='utf-8') as fin, \
                temporary.open('w', encoding='utf-8', newline='\n') as fout:
            words = []
            for line in fin:
                words.extend(line.split())
                if len(words) > TOKEN_BUFFER_LIMIT:
                    fout.write(' '.join(words) + '\n')
                    words = []
            if words:
                fout.write(' '.join(words) + '\n')
        temporary.replace(token_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def change(file_dir):
    """Convert all .lines (or legacy .tokens) files in the given directory."""
    directory = Path(file_dir)
    if not directory.is_dir():
        raise NotADirectoryError(directory)

    targets = {p.with_suffix('.tokens') for p in directory.glob('*.lines')
               if p.is_file()}
    targets.update(p for p in directory.glob('*.tokens') if p.is_file())

    if not targets:
        raise ValueError(f'No .lines or .tokens files found in {directory}')

    for token_path in sorted(targets):
        write_single_line(token_path)

    return len(targets)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Convert tokenized lines to n-gram training files.'
    )
    parser.add_argument('file_dir', help='Directory containing tokenized files')
    args = parser.parse_args()
    print(f'Prepared {change(args.file_dir)} .tokens files.')
