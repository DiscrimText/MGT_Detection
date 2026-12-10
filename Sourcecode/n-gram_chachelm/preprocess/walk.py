#!/usr/bin/env python3
"""Preprocess natural-language text for the DiscrimText n-gram model.

Each input .txt file produces:
    <id>.txt          original text
    <id>.txt.lines    WordPunctTokenizer output, preserving nonempty lines
    <id>.txt.tokens   flattened token file for SRILM / the cache model
A fileinfo.txt manifest maps the numeric IDs to the source file paths.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from nltk.tokenize import WordPunctTokenizer


# WordPunctTokenizer is the tokenizer specified in the DiscrimText paper.
# No Punkt resource download is required for this tokenizer.
tokenizer = WordPunctTokenizer()


def preprocess_text(text):
    """Remove blank lines and tokenize the remaining lines consistently."""
    tokenized_lines = []
    for line in text.splitlines():
        if not line.strip():
            continue
        tokens = tokenizer.tokenize(line)
        if tokens:
            tokenized_lines.append(' '.join(tokens))
    return '\n'.join(tokenized_lines)


def walk_dir(input_dir, output_dir, topdown=True):
    """Process .txt files recursively and preserve their source mapping."""
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError('Choose an output directory outside the input directory.')

    # Prevent stale files or duplicate IDs from silently entering training.
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f'Output directory must be empty: {output_dir}')

    output_dir.mkdir(parents=True, exist_ok=True)

    # Stable traversal gives deterministic numeric IDs for a fixed input tree.
    input_files = []
    for root, dirs, files in os.walk(input_dir, topdown=topdown):
        dirs.sort()
        for name in sorted(files):
            if name.endswith('.txt'):
                input_files.append(Path(root) / name)
    input_files.sort(key=lambda p: p.relative_to(input_dir).as_posix())

    if not input_files:
        raise ValueError(f'No .txt files found in {input_dir}')

    files_list = []
    for input_file in input_files:
        # A read/decode error is raised rather than silently dropping a sample.
        text = input_file.read_text(encoding='utf-8')
        processed_text = preprocess_text(text)
        if not processed_text:
            raise ValueError(f'No usable tokens in input file: {input_file}')

        index = len(files_list)
        raw_path = output_dir / f'{index}.txt'
        lines_path = output_dir / f'{index}.txt.lines'

        shutil.copyfile(input_file, raw_path)
        with lines_path.open('w', encoding='utf-8', newline='\n') as fout:
            fout.write(processed_text + '\n')

        files_list.append(input_file)
        print(f'Processing: {input_file} -> {lines_path.name}')

    # Use the current Python 3 interpreter, not a legacy shebang or shell.
    postprocessor = Path(__file__).resolve().parent / 'bin' / 'write_line.py'
    subprocess.run(
        [sys.executable, str(postprocessor), str(output_dir)],
        check=True
    )

    with (output_dir / 'fileinfo.txt').open(
            'w', encoding='utf-8', newline='\n') as fout:
        for index, source in enumerate(files_list):
            fout.write(f'{index}\t{source}\n')

    print(f'All files processed: {len(files_list)}')
    return len(files_list)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Preprocess text for DiscrimText Naturalness computation.'
    )
    parser.add_argument('input_dir', help='Directory containing source .txt files')
    parser.add_argument('output_dir', help='New or empty output directory')
    args = parser.parse_args()
    walk_dir(args.input_dir, args.output_dir)
