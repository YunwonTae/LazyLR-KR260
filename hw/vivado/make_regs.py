#!/usr/bin/env python3
"""make_regs.py — extract the s_axilite register map of a Vitis HLS IP from its driver header
(<ip_repo>/drivers/<top>_v1_0/src/x<top>_hw.h) into regs.json: {"args": {name: {"offset": int, "bits": int}}}.
usage: make_regs.py <ip_repo_dir> <top> <out.json>"""
import glob, json, re, sys

def main():
    repo, top, out = sys.argv[1:4]
    hs = glob.glob(f'{repo}/drivers/*/src/x{top.lower()}_hw.h')
    if not hs:
        sys.exit(f'no x{top.lower()}_hw.h under {repo}/drivers')
    txt = open(hs[0]).read()
    addr = dict((m.group(1), int(m.group(2), 16)) for m in re.finditer(r'#define\s+X\w+?_CONTROL_ADDR_(\w+?)_DATA\s+0x([0-9a-fA-F]+)', txt))
    bits = dict((m.group(1), int(m.group(2))) for m in re.finditer(r'#define\s+X\w+?_CONTROL_BITS_(\w+?)_DATA\s+(\d+)', txt))
    vld = dict((m.group(1), int(m.group(2), 16)) for m in re.finditer(r'#define\s+X\w+?_CONTROL_ADDR_(\w+?)_CTRL\s+0x([0-9a-fA-F]+)', txt))
    args = {}
    for k, off in addr.items():
        a = {'offset': off, 'bits': bits.get(k, 32)}
        if k in vld:
            a['ctrl_offset'] = vld[k]   # output scalar: bit0 = ap_vld
        args[k.lower()] = a
    reg = {'top': top, 'ap_ctrl': 0x00, 'gie': 0x04, 'ier': 0x08, 'isr': 0x0c, 'args': args, 'source': hs[0].rsplit('/', 1)[-1]}
    json.dump(reg, open(out, 'w'), indent=1)
    print(json.dumps(reg, indent=1))

if __name__ == '__main__':
    main()
