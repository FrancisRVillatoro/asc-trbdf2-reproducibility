"""Generate the paired cost table from the archived measurements."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'measurements'


def load(name):
    return json.loads((DATA / name).read_text())


def main():
    summaries = load('summary.json')
    constants = load('environment.json')['method_universal_constants_seconds']
    table = []
    for pair in load('pairs.json'):
        matched = {r['method']: r for r in summaries if
                   (r['case'], r['target']) == (pair['case'], pair['target'])}
        asc, radau = matched['rational'], matched['radau']
        ta, tr = asc['total'][1], radau['total'][1]
        table.append(dict(
            case=pair['case'], ceiling=pair['target'], rational_steps=asc['x'],
            radau_steps=int(radau['stats']['accepted']), radau_rtol=radau['x'],
            rational_error=asc['error'], radau_error=radau['error'],
            rational_quartiles_ms=' / '.join('%.4f'%(v*1000) for v in asc['total']),
            radau_quartiles_ms=' / '.join('%.4f'%(v*1000) for v in radau['total']),
            ratio_median_cold_plan=ta/tr, ratio_median_warm_plan=asc['solve'][1]/tr,
            ratio_including_universal_coefficient_startup=(ta+constants)/tr,
        ))
    with (DATA / 'paired_comparison.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == '__main__':
    main()
