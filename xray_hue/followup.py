"""Reproduce the extended analyses from aggregate official measurements."""
from pathlib import Path
import csv
import json
from statistics import mean, stdev

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/experiments.json").read_text(encoding="utf-8"))
RULE = CONFIG["selection"]
SEEDS = tuple(CONFIG["seeds"])
WIDTHS = tuple(RULE["candidates_deg"])
if WIDTHS != (0, 20, 40, 60) or RULE["reference_R"] != 0:
    raise ValueError("The archived results require C3, A20, C4 and A60, with C3 as reference")
ARMS = ('c3pds', 'a20pds', 'c4pds', 'a60pds')
METRICS = ('mAP50', 'mAP50_95')
EPS = RULE["epsilon_sweep_pp"]
TAU = RULE["tau_sweep_pp"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def summarize(row, label, values):
    row[label+'_mean'] = mean(values)
    row[label+'_sd'] = stdev(values)


def scores(row):
    values = [float(row[k]) for k in METRICS]
    check(all(0 <= x <= 1 for x in values), 'invalid score')
    return dict(zip(METRICS, (100*x for x in values)))


def choose(table, epsilon, tau):
    feasible = [x for x in table if x['drop_pp'] <= epsilon]
    check(feasible and tau >= 0, 'No feasible range or negative tie margin')
    best = max(x['W_pct'] for x in feasible)
    return min(x['R'] for x in feasible if best-x['W_pct'] <= tau)


def analyze(data, out):
    out.mkdir(parents=True, exist_ok=True)
    new = read(data/'followup_official.csv')
    check(len(new) == 57, 'follow-up rows')
    p, op = {}, {}
    for x in read(data/'pdsxray_official.csv') + new:
        a, s, v = x['arm'], int(x['seed']), x['view']
        if a == 'basehue40':
            check(int(x['images']) == 1776, 'OPIXray count')
            op['BaseHue40', s, int(v)] = scores(x)
        elif a in ARMS:
            k = WIDTHS[ARMS.index(a)], s, v
            n = {'clean':489, 'minus50':489, 'plus50':489, 'domain1_test':722,
                 'domain2':3657, 'domain2_pds':3657, 'domain3':5027, 'domain3_pds':5027}
            check(k not in p and int(x['images']) == n[v], str(k))
            p[k] = scores(x)
    check(len(p) == 96 and len(op) == 33, 'incomplete follow-up')
    for x in read(data/'opixray_official.csv'):
        if (x['detector'] == 'YOLO11n' and x['arm'] in ('Base','C3','C4')
                and x['angle_deg'] and x['variant'].startswith(('color_hue_', 'holdout_hue_', 'clean'))):
            k = x['arm'], int(x['seed']), int(x['angle_deg'])
            check(k not in op, 'duplicate angle')
            op[k] = scores(x)

    def valid(r, s, v, m='mAP50'):
        check(v in ('clean','minus50','plus50'), 'selection must use validation only')
        return p[r,s,v][m]

    tables, sweep, spans = [], [], []
    for group, seeds in [('pooled',SEEDS)] + [(str(s),[s]) for s in SEEDS]:
        tab = []
        for r in WIDTHS:
            row = dict(group=group, R=r)
            for m,prefix in zip(METRICS, ('','mAP50_95_')):
                row[prefix+'clean_pct'] = mean(valid(r,s,'clean',m) for s in seeds)
                row[prefix+'drop_pp'] = mean(valid(0,s,'clean',m)-valid(r,s,'clean',m) for s in seeds)
                row[prefix+'W_pct'] = mean(min(valid(r,s,v,m) for v in ('minus50','plus50')) for s in seeds)
            tab.append(row)
        tables.extend(tab)
        check(choose(tab, RULE['max_clean_drop_pp'], RULE['tie_margin_pp']) == 60, 'selection drift')
        edges = sorted({0., 2., *(z['drop_pp'] for z in tab if 0 < z['drop_pp'] < 2)})
        for left,right in zip(edges,edges[1:]):
            selected = choose(tab,left,.5)
            if spans and spans[-1]['group']==group and spans[-1]['R']==selected:
                spans[-1].update(upper_pp=right, upper_inclusive=right==2)
            else:
                spans.append(dict(group=group,lower_inclusive_pp=left,upper_pp=right,
                                  upper_inclusive=right==2,R=selected,tau_pp=.5))
        for e in EPS:
            for t in TAU:
                a = choose(tab,e,t)
                z = next(x for x in tab if x['R']==a)
                sweep.append(dict(group=group,epsilon_pp=e,tau_pp=t,selected_R=a,
                                  **{k:v for k,v in z.items() if k not in ('group','R')}))
    write(out/'pds_extended_validation.csv',tables)
    write(out/'pds_epsilon_tau.csv',sweep)
    write(out/'pds_epsilon_intervals.csv',spans)
    primary = [x for x in sweep if x['tau_pp']==.5]
    check([x['selected_R'] for x in primary if x['epsilon_pp']==1]==[60,40,60,40], 'epsilon check')
    write(out/'pds_epsilon.csv',primary)

    targets, angles = [], []
    for m in METRICS:
        for r in WIDTHS:
            for d in ['domain2','domain3']:
                def change(a,s):
                    return p[a,s,d+'_pds'][m]-p[a,s,d][m]
                row = dict(R=r,domain=d,metric=m)
                for v, label in zip(('domain1_test',d,d+'_pds'), ('domain1_test','original','recolored')):
                    summarize(row, label+'_pct', [p[r,s,v][m] for s in SEEDS])
                summarize(row,'change_pp',[change(r,s) for s in SEEDS])
                for a in (0,40):
                    summarize(row,'vs_R'+str(a)+'_pp',[change(r,s)-change(a,s) for s in SEEDS])
                targets.append(row)
        for v in [*range(-50,51,10),'lower']:
            def point(a,s):
                if v=='lower':
                    return min(op[a,s,k][m] for k in [-50,50])
                return op[a,s,v][m]
            row = dict(angle_or_lower=v,metric=m)
            for a in ('Base','C3','BaseHue40','C4'):
                summarize(row, a+'_pct', [point(a,s) for s in SEEDS])
            for a in ('Base','C4'):
                summarize(row,'BaseHue40_vs_'+a+'_pp',[point('BaseHue40',s)-point(a,s) for s in SEEDS])
            summarize(row, 'C4_vs_BaseHue40_pp', [point('C4', s) - point('BaseHue40', s) for s in SEEDS])
            angles.append(row)
    write(out/'pds_extended_targets.csv',targets)
    write(out/'opixray_basehue40.csv',angles)
    return tables


def holdout(rows, weights, validation):
    test = {}
    for x in rows:
        w = weights[x['slot']]
        k = w['R'], w['seed'], x['view']
        check(k not in test and x['weight_sha256']==w['sha256'] and int(x['images'])==722, 'test identity')
        test[k] = scores(x)
    check(len(test)==36, 'expected 36 test conditions')
    result = []
    for m, prefix in zip(METRICS, ('','mAP50_95_')):
        for r in WIDTHS:
            row = dict(R=r,metric=m)
            for v in ('clean','minus50','plus50'):
                summarize(row,v+'_pct',[test[r,s,v][m] for s in SEEDS])
            low = [min(test[r,s,v][m] for v in ('minus50','plus50')) for s in SEEDS]
            summarize(row,'lower_pct',low)
            row['validation_lower_pct'] = next(x[prefix+'W_pct'] for x in validation if x['group']=='pooled' and x['R']==r)
            row['test_minus_validation_pp'] = mean(low)-row['validation_lower_pct']
            for a in (0,40):
                summarize(row,'lower_vs_R'+str(a)+'_pp',
                          [l-min(test[a,s,v][m] for v in ('minus50','plus50')) for l,s in zip(low,SEEDS)])
            result.append(row)
    return result
