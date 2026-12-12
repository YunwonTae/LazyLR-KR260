"""kr260.py — PYNQ host helper shared by the KR260 board packages (Kria-PYNQ, Python 3).

Every bitstream is built by hw/vivado/bd.tcl and has the same shell:
  kernel  the HLS kernel (s_axilite 'control' on M_AXI_HPM0_FPD; m_axi gmem0..3 on S_AXI_HP0..3_FPD)
  timer   AXI Timer on the kernel clock, used here as a free-running 64-bit cascade counter whose
          capture input 0 is wired to kernel/interrupt (ap_done), so the done time is latched in hardware.
The register map of the kernel comes from <name>_regs.json next to the .bit (written by hw/vivado/make_regs.py from
the HLS driver header), so no PYNQ register_map parsing is needed.

    from kr260 import Board
    b = Board('m_v4.bit')                     # loads the overlay (needs <name>.hwh and <name>_regs.json)
    x = b.alloc(1 << 20, 'uint32')                # physically contiguous, device address in x.device_address
    r = b.run(rd0=x, wr0=y, rd_mask=1, ...)       # write args, start, wait; returns dict with cycles / seconds
    b.compare(out, 'golden/out.bin', 'bf16', atol=1e-2)

Timing: r['cycles'] = hardware-captured ap_done minus a counter read taken right before ap_start is written
(includes one AXI-Lite write latency, ~tens of cycles); r['cycles_poll'] = counter read after the poll loop saw
done (adds poll latency). Use kernels that process many tokens per call so this overhead is negligible, or subtract
b.start_overhead_cycles() measured on the same board.
"""
import json, os, time
import numpy as np

# AXI Timer (PG079) register offsets and TCSR bits
TCSR0, TLR0, TCR0, TCSR1, TLR1, TCR1 = 0x00, 0x04, 0x08, 0x10, 0x14, 0x18
MDT, UDT, GENT, CAPT, ARHT, LOAD, ENIT, ENT, TINT, PWMA, ENALL, CASC = [1 << i for i in range(12)]


def bf16_to_f32(a):
    return (np.asarray(a, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(a):
    """Round-to-nearest-even FP32 -> BF16 (as uint16)."""
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


class Board:
    def __init__(self, bitfile, regs_json=None, kernel='kernel', timer='timer', download=True):
        from pynq import Overlay
        self.bitfile = os.path.abspath(bitfile)
        self.ol = Overlay(self.bitfile, download=download)
        base = os.path.splitext(self.bitfile)[0]
        regs_json = regs_json or base + '_regs.json'
        self.regs = json.load(open(regs_json))
        self.k = getattr(self.ol, kernel).mmio
        self.t = getattr(self.ol, timer).mmio if hasattr(self.ol, timer) else None
        self.f_mhz = self._pl_clk_mhz()
        # the kernel may run on a PL MMCM (regs.json kernel_clk_source == 'mmcm'); pl_clk0 then only feeds it
        if self.regs.get('kernel_clk_source') == 'mmcm':
            fin = self.f_mhz
            if abs(fin - self.regs['pl_clk0_mhz']) > 0.5:
                print('WARNING: pl_clk0 is %.3f MHz, the MMCM was built for %.3f MHz input' % (fin, self.regs['pl_clk0_mhz']))
            self.f_mhz = self.regs['kernel_clk_mhz'] * fin / self.regs['pl_clk0_mhz']
        self._bufs = []
        if self.t is not None:
            self.timer_init()
        # ap_done -> interrupt line (drives the timer capture input)
        self.k.write(self.regs['gie'], 1)
        self.k.write(self.regs['ier'], 1)

    # ---------------------------------------------------------------- clock / timer
    @staticmethod
    def _pl_clk_mhz():
        try:
            from pynq.ps import Clocks
            return float(Clocks.fclk0_mhz)
        except Exception:
            return 200.0

    def timer_init(self):
        """64-bit cascade, count up, capture mode on capturetrig0 (hold first capture until TINT is cleared)."""
        t = self.t
        t.write(TCSR0, 0); t.write(TCSR1, 0)
        t.write(TLR0, 0); t.write(TLR1, 0)
        t.write(TCSR0, LOAD); t.write(TCSR1, LOAD)          # counters <- 0
        t.write(TCSR1, 0)
        t.write(TCSR0, CASC | MDT | CAPT | TINT)            # cascade, capture, ext trigger enabled, clear int
        t.write(TCSR0, CASC | MDT | CAPT | ENT)             # run

    def now(self):
        """Current 64-bit count (hi/lo/hi read to survive a carry)."""
        t = self.t
        while True:
            hi = t.read(TCR1); lo = t.read(TCR0); hi2 = t.read(TCR1)
            if hi == hi2:
                return (hi << 32) | lo

    def captured(self):
        """64-bit value latched at the last rising edge of kernel/interrupt (None if no capture since arm)."""
        t = self.t
        if not (t.read(TCSR0) & TINT):
            return None
        return (t.read(TLR1) << 32) | t.read(TLR0)

    def arm_capture(self):
        self.t.write(TCSR0, CASC | MDT | CAPT | ENT | TINT)   # TINT is write-1-to-clear

    # ---------------------------------------------------------------- buffers
    def alloc(self, shape, dtype, cacheable=False):
        from pynq import allocate
        b = allocate(shape=shape, dtype=dtype, cacheable=cacheable)
        self._bufs.append(b)
        return b

    def free(self):
        for b in self._bufs:
            try:
                b.freebuffer()
            except Exception:
                pass
        self._bufs = []

    # ---------------------------------------------------------------- registers
    def set_arg(self, name, value):
        a = self.regs['args'][name.lower()]
        if hasattr(value, 'device_address'):
            value.sync_to_device() if hasattr(value, 'sync_to_device') else None
            value = value.device_address
        value = int(value)
        self.k.write(a['offset'], value & 0xFFFFFFFF)
        if a['bits'] > 32:
            self.k.write(a['offset'] + 4, (value >> 32) & 0xFFFFFFFF)

    def get_arg(self, name):
        a = self.regs['args'][name.lower()]
        v = self.k.read(a['offset'])
        if a['bits'] > 32:
            v |= self.k.read(a['offset'] + 4) << 32
        return v

    def ctrl(self):
        return self.k.read(self.regs['ap_ctrl'])

    # ---------------------------------------------------------------- run
    def start(self):
        if not self.ctrl() & 0x4:
            raise RuntimeError('kernel not idle (ap_ctrl=0x%x)' % self.ctrl())
        self.k.write(self.regs['isr'], 0x3)          # clear ap_done/ap_ready interrupt status -> line low
        if self.t is not None:
            self.arm_capture()
        t0 = self.now() if self.t is not None else 0
        self.k.write(self.regs['ap_ctrl'], 1)
        return t0

    def wait(self, timeout=60.0):
        end = time.time() + timeout
        while True:
            c = self.ctrl()
            if (c & 0x2) or ((c & 0x4) and not (c & 0x1)):   # ap_done (clear-on-read) or idle with start cleared
                return
            if time.time() > end:
                raise TimeoutError('kernel did not finish in %.1f s (ap_ctrl=0x%x)' % (timeout, c))

    def run(self, timeout=60.0, **args):
        """Write args (buffers -> device address, synced to device), run once, return timing dict."""
        for k, v in args.items():
            self.set_arg(k, v)
        w0 = time.perf_counter()
        t0 = self.start()
        self.wait(timeout)
        t1 = self.now() if self.t is not None else 0
        w1 = time.perf_counter()
        cap = self.captured() if self.t is not None else None
        cyc = (cap - t0) if (cap is not None and cap >= t0) else None
        r = dict(cycles=cyc, cycles_poll=t1 - t0, wall_s=w1 - w0, f_mhz=self.f_mhz)
        best = cyc if cyc is not None else r['cycles_poll']
        r['seconds'] = best / (self.f_mhz * 1e6) if self.t is not None else r['wall_s']
        r['timing_source'] = 'timer-capture' if cyc is not None else ('timer-poll' if self.t is not None else 'wall')
        return r

    def start_overhead_cycles(self, n=100):
        """Median cycles of now(); write(ap_ctrl-like dummy) round trip: the fixed overhead in r['cycles']."""
        s = []
        for _ in range(n):
            a = self.now(); self.k.write(self.regs['isr'], 0); b = self.now(); s.append(b - a)
        return int(np.median(s))

    # ---------------------------------------------------------------- golden checks
    @staticmethod
    def compare(buf, golden, dtype='float32', atol=0.0, rtol=0.0, count=None):
        """Compare a device buffer with a golden .bin file. dtype 'bf16' means both are uint16 BF16 bit patterns.
        Returns dict(n, n_bad, max_abs, max_rel, ok)."""
        if hasattr(buf, 'sync_from_device'):
            buf.sync_from_device()
        if dtype == 'bf16':
            g = bf16_to_f32(np.fromfile(golden, dtype=np.uint16, count=count if count else -1))
            d = bf16_to_f32(np.asarray(buf).view(np.uint16).ravel()[:g.size])
        else:
            g = np.fromfile(golden, dtype=dtype, count=count if count else -1)
            d = np.asarray(buf).view(dtype).ravel()[:g.size]
        if np.issubdtype(g.dtype, np.integer):
            diff = np.abs(d.astype(np.int64) - g.astype(np.int64)).astype(np.float64)
            ref = np.abs(g.astype(np.float64))
        else:
            diff = np.abs(d.astype(np.float64) - g.astype(np.float64)); ref = np.abs(g.astype(np.float64))
        bad = diff > (atol + rtol * ref)
        return dict(n=int(g.size), n_bad=int(bad.sum()), max_abs=float(diff.max()) if diff.size else 0.0,
                    max_rel=float((diff / np.maximum(ref, 1e-30)).max()) if diff.size else 0.0, ok=bool(not bad.any()))

    @staticmethod
    def load_bin(buf, path, dtype):
        """Copy a .bin file into a device buffer (raw bytes) and sync it to the device."""
        a = np.fromfile(path, dtype=dtype)
        v = np.asarray(buf).view(dtype).ravel()
        if a.size > v.size:
            raise ValueError('%s: %d elements > buffer %d' % (path, a.size, v.size))
        v[:a.size] = a
        if hasattr(buf, 'sync_to_device'):
            buf.sync_to_device()
        return a.size
