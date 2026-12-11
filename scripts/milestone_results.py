#!/usr/bin/env python3
"""Reproduce the archived means or the final report's tables and comparisons."""
import argparse
import json
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'milestone_results'
FILES = ('original-paper-seed42.json', 'orbit-paper-seed42.json')
DATASETS = ('okvqa', 'ocrvqa', 'gqa', 'textvqa')


def print_final_report():
    """Derive the report's numerical comparisons from the seed-42 aggregate files."""
    config = REPO / 'configs'
    protocol = json.loads((config / 'paper_training_protocol.json').read_text())
    benchmarks = json.loads((config / 'paper_eval_provenance.json').read_text(encoding='utf-8'))
    ocr = benchmarks['ocrvqa']
    steps, remainder = divmod(protocol['train_samples'] * protocol['num_train_epochs'],
                              protocol['global_batch_size'])
    if remainder:
        raise ValueError('Training budget is not a whole number of global batches')
    print(f"Training protocol: seed {protocol['seed']}, {protocol['train_samples']:,} "
          f"examples, {protocol['num_train_epochs']} epochs, {steps:,} optimizer steps")
    print('\nTable 1. Expected evaluation sets (use verify_upstream_eval.py on prepared files)')
    print(f"OK-VQA   {benchmarks['okvqa']['count']:6,}  Agreement with human answers")
    print(f"OCR-VQA  {ocr['count']:6,}  Exact match after trimming and lowercasing")
    print(f"GQA      {benchmarks['gqa']['count']:6,}  Exact match on balanced test-dev questions")
    print(f"TextVQA  {benchmarks['textvqa']['count']:6,}  Agreement with human answers")

    records = []
    for filename in FILES:
        rows = json.loads((ROOT / filename).read_text(), parse_float=Decimal)
        if sorted(row['rank'] for row in rows) != sorted(protocol['ranks']):
            raise ValueError(f'{filename}: missing, duplicate or unexpected rank')
        records.append({row['rank']: row for row in rows})
    control, orbit = records
    print('\nTable 2. Scores (%) and rank-matched differences (percentage points)')
    print('Rank  Method       OK-VQA  OCR-VQA      GQA  TextVQA      Mean')
    differences = {}
    for rank in protocol['ranks']:
        if control[rank]['step'] != steps or orbit[rank]['seed'] != protocol['seed']:
            raise ValueError(f'Rank {rank}: checkpoint step or seed differs from protocol')
        for label, record in [('Control', control[rank]), ('OrbitStiefel', orbit[rank])]:
            scores = record['scores']
            values = [scores[key] for key in DATASETS]
            mean = sum(values) / len(values)
            # Archived means may include binary floating-point representation error.
            if abs(mean - record['source_mean']) > Decimal('1e-10'):
                raise ValueError(f'Rank {rank}, {label}: stored mean disagrees with scores')
            print(f'{rank:4}  {label:12}' + ''.join(f'{v:8.2f}' for v in values) + f'{mean:10.4f}')
        delta = {key: orbit[rank]['scores'][key] - control[rank]['scores'][key] for key in DATASETS}
        differences[rank] = delta
        mean_delta = sum(delta.values()) / len(delta)
        print(f"{rank:4}  {'Difference':12}" + ''.join(f'{v:+8.2f}' for v in delta.values())
              + f'{mean_delta:+10.4f}')

    print('\nTask contributions (percentage points) and net correct OCR-VQA answers')
    for rank, delta in differences.items():
        gains = sum(value for value in delta.values() if value > 0)
        losses = sum(value for value in delta.values() if value < 0)
        net_correct = delta['ocrvqa'] * ocr['count'] / 100
        if net_correct != net_correct.to_integral_value():
            raise ValueError(f'Rank {rank}: OCR-VQA difference implies a fractional answer')
        print(f'Rank {rank}: gains {gains:+.2f}, losses {losses:+.2f}, '
              f'OCR-VQA net correct {net_correct:+.0f}')

    delta = differences[64]
    reading = (delta['ocrvqa'] + delta['textvqa']) / 2
    other = (delta['okvqa'] + delta['gqa']) / 2
    # Solve w * reading + (1 - w) * other = 0 for the reading pair's weight w.
    print(f'Rank 64: reading pair {reading:+.3f} pp, other pair {other:+.3f} pp, '
          f'break-even reading weight {other / (other - reading):.3f}')


def main():
    """Default to the original two-decimal display of the archived means."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-report', action='store_true',
                        help='recompute both report tables and the accompanying contrasts')
    if parser.parse_args().final_report:
        print_final_report()
        return
    for filename in FILES:
        for run in json.loads((ROOT / filename).read_text()):
            mean = run['source_mean']
            print(f"{filename.removesuffix('.json'):35} rank={run['rank']:2} mean={mean:.2f}")


if __name__ == '__main__':
    main()
