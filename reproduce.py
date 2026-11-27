#!/usr/bin/env python3
"""Reproduce ASC TR-BDF2 evidence without changing the archived measurements."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
IGNORED_DIRS = {'.git', '.venv', '__pycache__', 'reproduced'}


def files(root: Path):
    return sorted(p for p in root.rglob('*') if p.is_file()
                  and not any(part in IGNORED_DIRS for part in p.relative_to(root).parts)
                  and p.suffix not in ('.pyc', '.pyo') and p.name != '.DS_Store')


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(root: Path, exact: bool):
    entries = {}
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        expected, rel = line.split('  ', 1)
        path = root / rel
        if len(expected) != 64 or rel in entries or path.is_symlink():
            raise RuntimeError(f'Invalid manifest entry: {rel}')
        if path.resolve().is_relative_to(root.resolve()) is False:
            raise RuntimeError(f'Unsafe manifest path: {rel}')
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f'Checksum mismatch or missing file: {path}')
        entries[rel] = expected
    if exact:
        actual = {p.relative_to(root).as_posix() for p in files(root)} - {'SHA256SUMS'}
        if actual != set(entries):
            raise RuntimeError(f'Inventory differs: unexpected={sorted(actual-set(entries))}; missing={sorted(set(entries)-actual)}')
    return entries


def verify():
    entries = verify_manifest(ROOT, True)
    original = verify_manifest(ROOT/'original', True)
    meta = json.loads((ROOT/'.zenodo.json').read_text())
    if meta.get('version') != '1.0.0' or meta.get('upload_type') != 'software':
        raise RuntimeError('Unexpected version or resource type')
    if meta.get('license') != 'mit' or meta['creators'][0].get('orcid') != '0000-0003-4314-6213':
        raise RuntimeError('License/creator metadata mismatch')
    if 'doi' in meta:
        raise RuntimeError('The first-release package deliberately has no preassigned DOI')
    cff = (ROOT/'CITATION.cff').read_text()
    for required in ('cff-version: 1.2.0', 'version: "1.0.0"', 'FrancisRVillatoro/asc-trbdf2-reproducibility'):
        if required not in cff:
            raise RuntimeError(f'Missing citation metadata: {required}')
    path = ROOT/'revision/ASC_TRBDF2_Fase6A_20261125/results'
    counts = {}
    for name, nrows, ngroups in [('raw_timings.json',715,65),('aligned_raw_timings.json',528,48)]:
        rows = json.loads((path/name).read_text())
        groups = Counter(tuple(r['key']) for r in rows)
        if len(rows) != nrows or len(groups) != ngroups or set(groups.values()) != {11}:
            raise RuntimeError(f'Unexpected campaign shape in {name}')
        if not all(isinstance(r['ns'], (int,float)) and r['ns']>0 and math.isfinite(r['error']) for r in rows):
            raise RuntimeError(f'Invalid measurements in {name}')
        counts[name] = {'records':len(rows),'configurations':len(groups)}
    if any(p.suffix in ('.tex','.bib','.zip') for p in files(ROOT)):
        raise RuntimeError('Editorial source/duplicate ZIP found in public package')
    result={'status':'PASS','files':len(entries),'original_files':len(original),'campaigns':counts}
    print(json.dumps(result,indent=2))
    return result


def run(cmd, cwd, log):
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    with log.open('w') as out:
        proc=subprocess.run(cmd,cwd=cwd,env=env,stdout=out,stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f'Command failed ({proc.returncode}); see {log}')


def checks(out: Path):
    verify()
    out.mkdir(parents=True,exist_ok=True)
    programs=[
        'original/new/check_observations.py',
        'original/new/check_sweep_counts.py',
        'original/new/check_terminal_transfer.py',
        'original/data/antecedentes_locales/canonical/certify.py',
        'original/data/antecedentes_locales/trees/colored_trees.py',
        'original/data/antecedentes_locales/bridge/verify_bridge.py',
        'original/data/pilot/verify_kernel.py',
        'original/new/check_bounded_cascade.py',
        'revision/ASC_TRBDF2_Fase6E_20261126/code/check_transfer.py',
        'revision/ASC_TRBDF2_Fase6C_20261126/verify_moments.py',
        'checks/independent_checks.py',
    ]
    results=[]
    # Several historical programs write beside their sources. Run all of them
    # in a disposable full copy, keeping the deposited evidence immutable.
    with tempfile.TemporaryDirectory(prefix='asc-trbdf2-checks-') as tmp:
        work=Path(tmp)/'repo'
        shutil.copytree(ROOT,work,ignore=shutil.ignore_patterns('.git','.venv','__pycache__','reproduced'))
        for index,rel in enumerate(programs,1):
            script=work/rel
            log=out/f'{index:02d}_{script.stem}.log'
            print(f'Checking {rel}',flush=True)
            run([sys.executable,str(script)],script.parent,log)
            results.append({'script':rel,'exit_code':0,'log':log.name})
    verify()
    (out/'checks.json').write_text(json.dumps({'status':'PASS','checks':results,'archived_files_unchanged':True},indent=2)+'\n')
    print(f'PASS: {len(results)} checks; archived files unchanged. Results: {out}')


def endpoint(out: Path, allow_difference: bool):
    verify()
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'endpoint_replay.json'
    run([sys.executable,str(ROOT/'checks/verify_endpoint.py'),str(ROOT),str(dest)],out,out/'endpoint.log')
    rows=json.loads(dest.read_text())
    if len(rows)!=48:
        raise RuntimeError(f'Expected 48 endpoint configurations, got {len(rows)}')
    exact=all(r['error_equal'] for r in rows)
    close=all(math.isclose(r['reproduced_error'],r['archived_error'],rel_tol=2e-5,abs_tol=2e-14) for r in rows)
    counters=all(r['counts_equal'] for r in rows)
    ceilings=all(r['within_ceiling'] for r in rows)
    passed=counters and ceilings and (exact or (allow_difference and close))
    report={'status':'PASS' if passed else 'FAIL','rows':len(rows),'bitwise_error_equality':exact,
            'counts_equal':counters,'ceilings_satisfied':ceilings,'within_documented_tolerance':close,
            'platform_tolerance_explicitly_allowed':allow_difference,'relative_tolerance':2e-5,'absolute_tolerance':2e-14}
    (out/'endpoint_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    verify()
    if not passed:
        raise RuntimeError('Endpoint replay differs; inspect endpoint_summary.json. No timings were changed.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('verify',help='Standard-library integrity and metadata check; no scientific dependency needed')
    for name in ('tables','checks','endpoint'):
        p=sub.add_parser(name)
        p.add_argument('--out',type=Path,default=ROOT/'reproduced'/name)
        if name=='endpoint': p.add_argument('--allow-platform-differences',action='store_true')
    args=parser.parse_args()
    if args.action=='verify': verify();return
    out=args.out.resolve()
    if out==ROOT or out.is_relative_to(ROOT/'original') or out.is_relative_to(ROOT/'revision'):
        raise RuntimeError('Output must not overwrite the archived evidence')
    if args.action=='tables':
        verify();out.mkdir(parents=True,exist_ok=True)
        run([sys.executable,str(ROOT/'regenerate_article.py'),'--paper',str(out)],ROOT,out/'tables.log')
        verify();print(f'Regenerated two tables and one figure from archived measurements: {out}')
    elif args.action=='checks': checks(out)
    elif args.action=='endpoint': endpoint(out,args.allow_platform_differences)


if __name__=='__main__':
    try: main()
    except (RuntimeError, OSError, ValueError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        sys.exit(1)
