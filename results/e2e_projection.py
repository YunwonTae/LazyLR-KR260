#!/usr/bin/env python3
"""e2e_projection.py — end-to-end decode PROJECTION for Mamba2-780M on one KR260 (a model, not a measurement).

Amdahl step model: one decode step = one new token for each of B sequences, everything from one DDR4 channel,
phases not overlapped:
    t_weight = 2 B/param x params / BW         (BF16 weights read once per step, shared by the batch)
    t_state  = B x heads x (kernel time per head per token)
Kernel time per head per token = cycles / kernel clock, with cycles = max(co-sim cycles, DDR-bound cycles).
Model constants: Mamba2-780M (state-spaces/mamba2-780m): d_model 1536, 48 layers, 48 heads of 64 x 128 per layer
(2304 recurrent heads), 780,161,280 parameters; DDR4 peak 19.2 GB/s.
    python3 results/e2e_projection.py      # -> results/e2e_projection.csv
"""
import csv, os

PARAMS, HEADS, BW = 780161280, 48 * 48, 19.2e9
KERNELS = [  # design, cycles per token-head, kernel clock (MHz), cycle source
    ('eager BF16', 358.0, 199.998, 'DDR bound (co-sim 317.9)'),
    ('eager INT12', 294.3, 199.998, 'co-sim (DDR bound 283.3)'),
    ('LazyLR, 180 MHz bitstream', 231.5, 179.998, 'co-sim (DDR bound 100.7)'),
    ('LazyLR, 166.7 MHz fallback', 231.5, 166.665, 'co-sim (DDR bound 100.7)'),
]
rows = []
t_w = 2.0 * PARAMS / BW
for B in (1, 8, 32, 64):
    T = {d: t_w + B * HEADS * c / (f * 1e6) for d, c, f, _ in KERNELS}
    for d, c, f, src in KERNELS:
        ts = B * HEADS * c / (f * 1e6)
        rows.append(dict(batch=B, design=d, kernel_cycles_per_token_head=c, kernel_clock_MHz=f, cycle_source=src,
                         t_weight_ms='%.3f' % (1e3 * t_w), t_state_ms='%.3f' % (1e3 * ts), t_step_ms='%.3f' % (1e3 * T[d]),
                         state_share='%.3f' % (ts / T[d]), tokens_per_s='%.2f' % (B / T[d]),
                         speedup_vs_eager_int12='%.3f' % (T['eager INT12'] / T[d]),
                         speedup_vs_eager_bf16='%.3f' % (T['eager BF16'] / T[d]), source='model'))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e2e_projection.csv')
with open(out, 'w', newline='') as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader(); w.writerows(rows)
for r in rows:
    print('B=%-3d %-28s state share %s  vs eager INT12 %s  vs eager BF16 %s' % (
        r['batch'], r['design'], r['state_share'], r['speedup_vs_eager_int12'], r['speedup_vs_eager_bf16']))
print('wrote', out)
