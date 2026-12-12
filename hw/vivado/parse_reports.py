#!/usr/bin/env python3
"""parse_reports.py — turn bd.tcl reports into a one-row-per-scope CSV (source tag vivado-impl).
usage: parse_reports.py <out_dir> [csv_path]   (default csv: <out_dir>/<name>_impl.csv)
Rows: scope=total (whole device, from utilization.rpt) and scope=kernel (the HLS kernel cell, from
utilization_hier.rpt). WNS/TNS/WHS are post-route (impl_1); achievable MHz = 1000 / (period - WNS)."""
import csv, os, re, sys

def stats(path):
    d = {}
    for line in open(path):
        k, _, v = line.strip().partition(' ')
        d[k] = v
    return d

def total_util(path):
    want = {'CLB LUTs': 'LUT', 'CLB Registers': 'FF', 'Block RAM Tile': 'BRAM36', 'URAM': 'URAM', 'DSPs': 'DSP'}
    out = {}
    for line in open(path):
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) >= 5 and cells[0].rstrip('*') .strip() in want:
            key = want[cells[0].rstrip('*').strip()]
            if key in out:
                continue
            try:
                used = float(cells[1]); avail = float(cells[-2]); pct = float(cells[-1])
            except ValueError:
                continue
            out[key] = (used, avail, pct)
    return out

def hier_util(path, inst='kernel'):
    """Row of the hierarchical utilization table whose instance name is <inst> (depth-1 cell of the wrapper)."""
    hdr = None
    for line in open(path):
        if not line.startswith('|'):
            continue
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if cells[0] == 'Instance':
            hdr = cells
        elif hdr and cells[0] == inst:
            return dict(zip(hdr, cells))
    return None

def main():
    out_dir = os.path.abspath(sys.argv[1])
    st = stats(os.path.join(out_dir, 'reports', 'impl_stats.txt'))
    name = st['name']
    csv_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(out_dir, f'{name}_impl.csv')
    tot = total_util(os.path.join(out_dir, 'reports', 'utilization.rpt'))
    period = float(st['period_ns']); wns = float(st['WNS'])
    ach = 1000.0 / (period - wns)
    cols = ['name', 'top', 'scope', 'LUT', 'LUT_pct', 'FF', 'FF_pct', 'DSP', 'DSP_pct', 'BRAM36', 'BRAM_pct',
            'URAM', 'URAM_pct', 'WNS_ns', 'TNS_ns', 'WHS_ns', 'period_ns', 'achievable_MHz', 'pl_clk_MHz_actual',
            'timing_met', 'source']
    base = dict(name=name, top=st['top'], WNS_ns=st['WNS'], TNS_ns=st['TNS'], WHS_ns=st['WHS'], period_ns=st['period_ns'],
                achievable_MHz=f'{ach:.1f}', pl_clk_MHz_actual=st.get('pl_clk_mhz_actual', ''),
                timing_met='yes' if wns >= 0 and float(st['WHS']) >= 0 else 'no', source='vivado-impl')
    rows = []
    r = dict(base, scope='total')
    for k in ['LUT', 'FF', 'DSP', 'BRAM36', 'URAM']:
        u, a, p = tot.get(k, ('', '', ''))
        r[k] = int(u) if u != '' and float(u).is_integer() else u
        r['BRAM_pct' if k == 'BRAM36' else k + '_pct'] = p
    rows.append(r)
    h = hier_util(os.path.join(out_dir, 'reports', 'utilization_hier.rpt'))
    if h:
        r = dict(base, scope='kernel')
        m = {'LUT': 'Total LUTs', 'FF': 'FFs', 'DSP': 'DSP Blocks', 'BRAM36': 'RAMB36', 'URAM': 'URAM'}
        for k, col in m.items():
            v = h.get(col, '')
            if k == 'BRAM36':  # tiles = RAMB36 + RAMB18/2
                try:
                    v = float(h.get('RAMB36', 0)) + float(h.get('RAMB18', 0)) / 2
                except ValueError:
                    v = ''
            r[k] = v
            if v != '' and k in tot and tot[k][1]:
                r['BRAM_pct' if k == 'BRAM36' else k + '_pct'] = round(100.0 * float(v) / tot[k][1], 2)
        rows.append(r)
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(open(csv_path).read())

if __name__ == '__main__':
    main()
