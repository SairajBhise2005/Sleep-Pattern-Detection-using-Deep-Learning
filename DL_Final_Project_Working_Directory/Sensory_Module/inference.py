"""
MAX30105 -> LSTM anomaly inference.

Streams readings (timestamp, ir, red, heart_rate, spo2, valid_hr, valid_spo2)
from a MAX30105 sensor (over serial) or a CSV replay, normalises them with the
same MinMaxScaler fit used at training time, maintains a 10-step sliding window,
and runs the trained ONNX model. Each prediction is gated by:

  * temporal-pattern checks   (sample-rate stability, stuck signal, low-quality
                               flags, z-score spike on raw IR/Red)
  * additive Gaussian noise   (robustness probe; off by default)
  * a per-cycle latency budget (skip / flag if read+infer exceed deadline)

Run `python inference.py --help` for options.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# Feature order MUST match training (see Sensory_Model notebook, cell 3).
FEATURES = ["timestamp", "ir", "red", "heart_rate", "spo2", "valid_hr", "valid_spo2"]
TIMESTEPS = 10
DEFAULT_SAMPLE_PERIOD_S = 6.0  # CSVs are sampled ~every 6 s
HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "Model" / "lstm_model (1).onnx"
DEFAULT_DATA_DIR = HERE / "Data"


# ---------------------------------------------------------------------------
# Reading types
# ---------------------------------------------------------------------------

@dataclass
class Reading:
    timestamp: float          # unix seconds
    ir: float
    red: float
    heart_rate: float
    spo2: float
    valid_hr: int
    valid_spo2: int

    def as_vector(self) -> np.ndarray:
        return np.array(
            [self.timestamp, self.ir, self.red, self.heart_rate,
             self.spo2, self.valid_hr, self.valid_spo2],
            dtype=np.float64,
        )


# ---------------------------------------------------------------------------
# Sources: serial sensor + CSV replay
# ---------------------------------------------------------------------------

class SerialSource:
    """
    Reads one line per sample from a microcontroller wired to a MAX30105.
    Expected line format (CSV, no header):
        ir,red,heart_rate,spo2,valid_hr,valid_spo2
    The host adds the timestamp on receipt.
    """

    def __init__(self, port: str, baud: int = 115200, timeout_s: float = 2.0,
                 debug_raw: bool = False):
        try:
            import serial  # pyserial; imported lazily so CSV mode has no extra dep
        except ImportError as e:
            raise SystemExit("pyserial is required for --source serial; pip install pyserial") from e
        self._ser = serial.Serial(port, baud, timeout=timeout_s)
        # Drop any partial line buffered before we connected.
        self._ser.reset_input_buffer()
        self._debug_raw = debug_raw

    def __iter__(self) -> Iterator[Reading]:
        while True:
            raw = self._ser.readline()
            if not raw:
                if self._debug_raw:
                    print("# [raw] (timeout, no bytes)", file=sys.stderr, flush=True)
                continue  # timeout; keep waiting
            line = raw.decode("utf-8", errors="replace").strip()
            if self._debug_raw:
                print(f"# [raw] {line!r}", file=sys.stderr, flush=True)
            if not line or line.startswith("#"):
                continue
            try:
                parts = line.split(",")
                ir, red, hr, spo2, vhr, vspo2 = parts[:6]
                yield Reading(
                    timestamp=time.time(),
                    ir=float(ir), red=float(red),
                    heart_rate=float(hr), spo2=float(spo2),
                    valid_hr=int(vhr), valid_spo2=int(vspo2),
                )
            except (ValueError, IndexError):
                if self._debug_raw:
                    print(f"# [raw] DROPPED (parse error): {line!r}",
                          file=sys.stderr, flush=True)
                continue


class CsvReplaySource:
    """Replays a CSV at real-time speed (or a multiplier) for testing."""

    def __init__(self, csv_path: Path, speed: float = 1.0):
        self._df = pd.read_csv(csv_path)
        self._df["timestamp"] = pd.to_datetime(self._df["timestamp"], errors="coerce")
        self._df = self._df.dropna(subset=["timestamp"]).reset_index(drop=True)
        self._speed = max(speed, 1e-6)

    def __iter__(self) -> Iterator[Reading]:
        prev_ts: Optional[pd.Timestamp] = None
        for _, row in self._df.iterrows():
            if prev_ts is not None and self._speed < float("inf"):
                delta = (row["timestamp"] - prev_ts).total_seconds() / self._speed
                if delta > 0:
                    time.sleep(delta)
            prev_ts = row["timestamp"]
            yield Reading(
                timestamp=row["timestamp"].timestamp(),
                ir=float(row["ir"]), red=float(row["red"]),
                heart_rate=float(row["heart_rate"]),
                spo2=float(row["spo2"]),
                valid_hr=int(row["valid_hr"]),
                valid_spo2=int(row["valid_spo2"]),
            )


# ---------------------------------------------------------------------------
# Demo anomaly injector — for showing the LSTM reacting to known-bad samples
# ---------------------------------------------------------------------------

class DemoAnomalyInjector:
    """
    Periodically replaces incoming readings with synthetic anomalies so you can
    visibly demonstrate the LSTM raising its probability in response. Each
    "anomaly event" lasts `run_length` consecutive samples and cycles through a
    few canonical fault modes.
    """

    KINDS = ["hr_spike", "spo2_drop", "ir_red_spike", "stuck", "invalid_flags"]

    def __init__(self, period: int = 15, run_length: int = 3):
        self.period = max(period, 1)
        self.run_length = max(run_length, 1)
        self._kind: Optional[str] = None
        self._left: int = 0
        self._cycle: int = 0
        self._stuck_anchor: Optional[Reading] = None

    def maybe_inject(self, idx: int, reading: Reading) -> tuple[Reading, Optional[str]]:
        # Start a new event every `period` samples (skip idx 0 so the warmup window is clean).
        if self._left == 0 and idx > 0 and idx % self.period == 0:
            self._kind = self.KINDS[self._cycle % len(self.KINDS)]
            self._left = self.run_length
            self._cycle += 1
            self._stuck_anchor = reading if self._kind == "stuck" else None
        if self._left == 0:
            return reading, None
        out = self._apply(reading, self._kind)
        self._left -= 1
        if self._left == 0:
            self._stuck_anchor = None
        return out, self._kind

    def _apply(self, r: Reading, kind: Optional[str]) -> Reading:
        if kind == "hr_spike":
            return Reading(r.timestamp, r.ir, r.red, 220.0, r.spo2, r.valid_hr, r.valid_spo2)
        if kind == "spo2_drop":
            return Reading(r.timestamp, r.ir, r.red, r.heart_rate, 60.0, r.valid_hr, r.valid_spo2)
        if kind == "ir_red_spike":
            return Reading(r.timestamp, r.ir * 4.0, r.red * 4.0,
                           r.heart_rate, r.spo2, r.valid_hr, r.valid_spo2)
        if kind == "stuck":
            anchor = self._stuck_anchor or r
            return Reading(r.timestamp, anchor.ir, anchor.red,
                           anchor.heart_rate, anchor.spo2,
                           anchor.valid_hr, anchor.valid_spo2)
        if kind == "invalid_flags":
            return Reading(r.timestamp, r.ir, r.red, r.heart_rate, r.spo2, 0, 0)
        return r


# ---------------------------------------------------------------------------
# Scaler — refit on training corpus so live samples land in [0,1]
# ---------------------------------------------------------------------------

def fit_scaler(data_dir: Path) -> MinMaxScaler:
    """Recreate the training-time MinMaxScaler from the CSVs in Data/."""
    csvs = sorted(data_dir.glob("*.csv"))
    if not csvs:
        raise SystemExit(f"No CSVs found in {data_dir}; cannot fit scaler.")
    frames = []
    for path in csvs:
        df = pd.read_csv(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
        df = df.dropna(subset=["timestamp"])
        df["timestamp"] = df["timestamp"].astype(np.int64) // 10**9
        frames.append(df[FEATURES])
    combined = pd.concat(frames, ignore_index=True).fillna(0)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(combined.values)
    return scaler


# ---------------------------------------------------------------------------
# Temporal-pattern checks — guard rails on the raw stream
# ---------------------------------------------------------------------------

@dataclass
class TemporalGuard:
    """
    Looks at the raw window (pre-scaling) and reports issues that should make
    the caller distrust an inference result. None of these reject samples on
    their own — they annotate the prediction so downstream code can decide.
    """
    expected_period_s: float = DEFAULT_SAMPLE_PERIOD_S
    period_tol: float = 0.5            # fraction of expected_period
    stuck_tol: float = 1.0             # max abs-diff across window for "stuck"
    spike_z: float = 4.0               # z-score above which IR/Red looks like a spike

    def check(self, window: list[Reading]) -> list[str]:
        flags: list[str] = []
        if len(window) < 2:
            return flags

        ts = np.array([r.timestamp for r in window])
        deltas = np.diff(ts)
        # 1) sample-rate stability
        lo = self.expected_period_s * (1 - self.period_tol)
        hi = self.expected_period_s * (1 + self.period_tol)
        if np.any(deltas < lo) or np.any(deltas > hi):
            flags.append(
                f"sample_rate_drift(min={deltas.min():.2f}s,max={deltas.max():.2f}s,"
                f"expected={self.expected_period_s:.2f}s)"
            )
        # 2) flat / stuck signal across the window
        ir = np.array([r.ir for r in window])
        red = np.array([r.red for r in window])
        if (ir.max() - ir.min()) < self.stuck_tol and (red.max() - red.min()) < self.stuck_tol:
            flags.append("stuck_signal")
        # 3) low-quality samples in window (sensor self-reports)
        invalid = sum(1 for r in window if not (r.valid_hr and r.valid_spo2))
        if invalid > len(window) // 2:
            flags.append(f"low_quality({invalid}/{len(window)})")
        # 4) z-score spike on the most recent IR/Red sample
        if len(window) >= 4:
            mu_ir, sd_ir = ir[:-1].mean(), ir[:-1].std() + 1e-6
            mu_red, sd_red = red[:-1].mean(), red[:-1].std() + 1e-6
            z_ir = abs((ir[-1] - mu_ir) / sd_ir)
            z_red = abs((red[-1] - mu_red) / sd_red)
            if z_ir > self.spike_z or z_red > self.spike_z:
                flags.append(f"spike(z_ir={z_ir:.1f},z_red={z_red:.1f})")
        return flags


# ---------------------------------------------------------------------------
# Noise injection — applied to the *scaled* window before inference
# ---------------------------------------------------------------------------

def add_noise(scaled: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    if level <= 0:
        return scaled
    noisy = scaled + rng.normal(loc=0.0, scale=level, size=scaled.shape)
    return np.clip(noisy, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Latency tracking
# ---------------------------------------------------------------------------

@dataclass
class LatencyStats:
    deadline_ms: float
    read_ms: float = 0.0
    scale_ms: float = 0.0
    infer_ms: float = 0.0
    total_ms: float = 0.0
    deadline_hit: bool = False

    def __str__(self) -> str:
        return (f"read={self.read_ms:5.1f}ms scale={self.scale_ms:5.1f}ms "
                f"infer={self.infer_ms:5.1f}ms total={self.total_ms:6.1f}ms "
                f"{'OK' if not self.deadline_hit else 'OVER'}")


# ---------------------------------------------------------------------------
# Pretty output — column-aligned table with optional ANSI color
# ---------------------------------------------------------------------------

_ANSI = {
    "reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "cyan": "\033[36m", "magenta": "\033[35m",
}


def enable_color(force: bool = False) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if not force and not sys.stdout.isatty():
        return False
    if sys.platform == "win32":
        # No-op call enables VT (ANSI) processing on legacy Windows consoles.
        os.system("")
    return True


def _c(text: str, color: str, enabled: bool) -> str:
    if not enabled or not color:
        return text
    return f"{_ANSI[color]}{text}{_ANSI['reset']}"


TABLE_HEADER = (
    f"{'idx':>5}  {'time':<8}  "
    f"{'IR':>7} {'Red':>7} {'HR':>6} {'SpO2':>5} {'V':>3}  "
    f"{'prob':>6} {'pred':<7}  "
    f"{'inject':<14} {'flags':<32} {'latency':<8}"
)


def _prob_color(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "red"
    if prob >= threshold * 0.7:
        return "yellow"
    return "green"


def format_table_row(idx: int, reading: Reading, prob: float, label: int,
                     threshold: float, inject_kind: Optional[str],
                     flags: list[str], latency: LatencyStats,
                     color_on: bool) -> str:
    time_str = datetime.fromtimestamp(reading.timestamp).strftime("%H:%M:%S")
    valid = f"{reading.valid_hr}/{reading.valid_spo2}"

    pred_text = "ANOMALY" if label else "ok"
    pred_padded = f"{pred_text:<7}"
    pred_styled = _c(pred_padded, "red" if label else "green", color_on)

    prob_padded = f"{prob:>6.3f}"
    prob_styled = _c(prob_padded, _prob_color(prob, threshold), color_on)

    inject_text = inject_kind or "-"
    inject_padded = f"{inject_text:<14}"
    inject_styled = _c(inject_padded, "yellow", color_on) if inject_kind else inject_padded

    flags_text = "|".join(flags) if flags else "-"
    if len(flags_text) > 32:
        flags_text = flags_text[:29] + "..."
    flags_padded = f"{flags_text:<32}"
    flags_styled = _c(flags_padded, "magenta", color_on) if flags else flags_padded

    latency_text = f"{latency.total_ms:5.1f}ms"
    latency_padded = f"{latency_text:<8}"
    latency_styled = _c(latency_padded, "red", color_on) if latency.deadline_hit else latency_padded

    line = (
        f"{idx:>5}  {time_str:<8}  "
        f"{reading.ir:>7.0f} {reading.red:>7.0f} "
        f"{reading.heart_rate:>6.1f} {reading.spo2:>5.1f} {valid:>3}  "
        f"{prob_styled} {pred_styled}  "
        f"{inject_styled} {flags_styled} {latency_styled}"
    )
    # Bold the entire row when the model fires, so anomalies pop visually.
    if label and color_on:
        line = f"{_ANSI['bold']}{line}{_ANSI['reset']}"
    return line


def format_csv_row(idx: int, reading: Reading, prob: float, label: int,
                   inject_kind: Optional[str], flags: list[str],
                   latency: LatencyStats) -> str:
    iso = datetime.fromtimestamp(reading.timestamp).isoformat(timespec="seconds")
    return (
        f"{idx},{iso},"
        f"{reading.ir:.0f},{reading.red:.0f},"
        f"{reading.heart_rate:.1f},{reading.spo2:.1f},"
        f"{reading.valid_hr},{reading.valid_spo2},"
        f"{prob:.4f},{label},"
        f"{inject_kind or '-'},{'|'.join(flags) or '-'},{latency}"
    )


def format_table_warmup(idx: int, reading: Reading, n: int, target: int,
                        inject_kind: Optional[str], flags: list[str],
                        color_on: bool) -> str:
    """Row shown while we're still filling the LSTM's input window."""
    time_str = datetime.fromtimestamp(reading.timestamp).strftime("%H:%M:%S")
    valid = f"{reading.valid_hr}/{reading.valid_spo2}"

    pred_text = f"warm{n}/{target}"
    pred_padded = f"{pred_text:<7}"
    pred_styled = _c(pred_padded, "cyan", color_on)

    prob_padded = f"{'----':>6}"
    prob_styled = _c(prob_padded, "dim", color_on)

    inject_text = inject_kind or "-"
    inject_padded = f"{inject_text:<14}"
    inject_styled = _c(inject_padded, "yellow", color_on) if inject_kind else inject_padded

    flags_text = "|".join(flags) if flags else "-"
    if len(flags_text) > 32:
        flags_text = flags_text[:29] + "..."
    flags_padded = f"{flags_text:<32}"

    return (
        f"{idx:>5}  {time_str:<8}  "
        f"{reading.ir:>7.0f} {reading.red:>7.0f} "
        f"{reading.heart_rate:>6.1f} {reading.spo2:>5.1f} {valid:>3}  "
        f"{prob_styled} {pred_styled}  "
        f"{inject_styled} {flags_padded} {'-':<8}"
    )


def format_csv_warmup(idx: int, reading: Reading, n: int, target: int,
                      inject_kind: Optional[str], flags: list[str]) -> str:
    iso = datetime.fromtimestamp(reading.timestamp).isoformat(timespec="seconds")
    return (
        f"{idx},{iso},"
        f"{reading.ir:.0f},{reading.red:.0f},"
        f"{reading.heart_rate:.1f},{reading.spo2:.1f},"
        f"{reading.valid_hr},{reading.valid_spo2},"
        f"-,warm{n}/{target},"
        f"{inject_kind or '-'},{'|'.join(flags) or '-'},-"
    )


# ---------------------------------------------------------------------------
# Inference engine
# ---------------------------------------------------------------------------

class LSTMInference:
    def __init__(self, model_path: Path, scaler: MinMaxScaler):
        if not model_path.exists():
            raise SystemExit(f"ONNX model not found: {model_path}")
        # Single-threaded keeps per-call latency predictable on small models.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.scaler = scaler

    def predict(self, window_raw: np.ndarray) -> tuple[float, np.ndarray]:
        """Returns (probability, scaled_window). Caller may pre-mutate the scaled window."""
        scaled = self.scaler.transform(window_raw).astype(np.float32)
        return self._run(scaled), scaled

    def predict_scaled(self, scaled: np.ndarray) -> float:
        return self._run(scaled.astype(np.float32))

    def _run(self, scaled: np.ndarray) -> float:
        batch = scaled[np.newaxis, :, :]
        out = self.session.run([self.output_name], {self.input_name: batch})[0]
        return float(out.ravel()[0])


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    scaler = fit_scaler(Path(args.data_dir))
    engine = LSTMInference(Path(args.model), scaler)
    guard = TemporalGuard(expected_period_s=args.expected_period)
    rng = np.random.default_rng(args.seed)

    if args.source == "serial":
        source: Iterator[Reading] = iter(
            SerialSource(args.port, args.baud, debug_raw=args.debug_raw)
        )
        print(f"# Listening on {args.port} @ {args.baud} baud "
              f"(window={TIMESTEPS}, expected_period={args.expected_period:.1f}s "
              f"-> ~{TIMESTEPS * args.expected_period:.0f}s warmup)",
              file=sys.stderr)
    else:
        csv_path = Path(args.csv) if args.csv else next(Path(args.data_dir).glob("*.csv"))
        source = iter(CsvReplaySource(csv_path, speed=args.speed))
        print(f"# Replaying {csv_path} at {args.speed}x", file=sys.stderr)

    window: deque[Reading] = deque(maxlen=TIMESTEPS)
    deadline_s = args.deadline_ms / 1000.0
    threshold = args.threshold
    over_budget = 0
    total = 0

    injector: Optional[DemoAnomalyInjector] = None
    if args.demo_anomaly:
        injector = DemoAnomalyInjector(period=args.demo_period, run_length=args.demo_run)
        print(f"# Demo mode: injecting {DemoAnomalyInjector.KINDS} every "
              f"{args.demo_period} samples for {args.demo_run} samples each.",
              file=sys.stderr)
    demo_injected = 0
    demo_caught = 0

    color_on = (args.format == "table") and not args.no_color and enable_color()
    if args.format == "table":
        print(TABLE_HEADER, flush=True)
        print("-" * len(TABLE_HEADER), flush=True)
    else:
        print("idx,iso_ts,ir,red,hr,spo2,vhr,vspo2,prob,label,inject,flags,latency",
              flush=True)
    for idx, reading in enumerate(source):
        cycle_start = time.perf_counter()

        inject_kind: Optional[str] = None
        if injector is not None:
            reading, inject_kind = injector.maybe_inject(idx, reading)

        t0 = time.perf_counter()
        window.append(reading)
        read_ms = (time.perf_counter() - t0) * 1000.0

        if len(window) < TIMESTEPS:
            warmup_flags = guard.check(list(window))
            if args.format == "table":
                line = format_table_warmup(idx, reading, len(window), TIMESTEPS,
                                           inject_kind, warmup_flags, color_on)
            else:
                line = format_csv_warmup(idx, reading, len(window), TIMESTEPS,
                                         inject_kind, warmup_flags)
            print(line, flush=True)
            continue

        flags = guard.check(list(window))

        t0 = time.perf_counter()
        raw = np.stack([r.as_vector() for r in window])
        prob, scaled = engine.predict(raw)
        scale_ms = 0.0  # folded into infer below; broken out next
        # Re-run with noise if requested (simulates a noisier ADC / motion artefact).
        if args.noise > 0:
            t_noise = time.perf_counter()
            scaled_noisy = add_noise(scaled, args.noise, rng)
            scale_ms = (time.perf_counter() - t_noise) * 1000.0
            t_infer = time.perf_counter()
            prob = engine.predict_scaled(scaled_noisy)
            infer_ms = (time.perf_counter() - t_infer) * 1000.0
        else:
            infer_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - cycle_start) * 1000.0
        deadline_hit = total_ms > args.deadline_ms
        over_budget += int(deadline_hit)
        total += 1

        if deadline_hit:
            flags.append(f"latency_over({total_ms:.0f}ms>{args.deadline_ms:.0f}ms)")

        label = int(prob > threshold)
        if inject_kind is not None:
            demo_injected += 1
            if label == 1:
                demo_caught += 1
        latency = LatencyStats(args.deadline_ms, read_ms, scale_ms, infer_ms, total_ms, deadline_hit)
        if args.format == "table":
            line = format_table_row(idx, reading, prob, label, threshold,
                                    inject_kind, flags, latency, color_on)
        else:
            line = format_csv_row(idx, reading, prob, label, inject_kind, flags, latency)
        print(line, flush=True)

        # Honour deadline by yielding remaining time only when we have headroom.
        elapsed = time.perf_counter() - cycle_start
        if args.source == "serial" and deadline_s > elapsed:
            # Don't sleep on serial — readline already paces us by sample arrival.
            pass

    if total:
        pct = 100.0 * over_budget / total
        print(f"# Latency: {over_budget}/{total} cycles over {args.deadline_ms:.0f} ms "
              f"deadline ({pct:.1f}%)", file=sys.stderr)
    if injector is not None and demo_injected:
        catch_pct = 100.0 * demo_caught / demo_injected
        print(f"# Demo: LSTM raised label on {demo_caught}/{demo_injected} injected "
              f"anomaly samples ({catch_pct:.1f}%)", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=["serial", "csv"], default="csv",
                   help="Where to read samples from (default: csv replay).")
    p.add_argument("--port", default="COM3",
                   help="Serial port for MAX30105 microcontroller (serial mode).")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--csv", default=None,
                   help="CSV file to replay (defaults to first file in --data-dir).")
    p.add_argument("--speed", type=float, default=10.0,
                   help="CSV replay speed multiplier (default 10x; use 1.0 for real time).")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                   help="Directory holding training CSVs (used to refit the scaler).")
    p.add_argument("--model", default=str(DEFAULT_MODEL),
                   help="Path to the ONNX model.")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Probability threshold for raising the anomaly label.")
    p.add_argument("--noise", type=float, default=0.0,
                   help="Std-dev of Gaussian noise added to the scaled window (0 = off). "
                        "0.005 matches training-time augmentation.")
    p.add_argument("--expected-period", type=float, default=DEFAULT_SAMPLE_PERIOD_S,
                   help="Expected seconds between samples (used by the temporal guard).")
    p.add_argument("--deadline-ms", type=float, default=50.0,
                   help="Per-cycle latency budget. Cycles over budget are flagged.")
    p.add_argument("--demo-anomaly", action="store_true",
                   help="Periodically inject synthetic anomalies into the stream "
                        "(HR spike, SpO2 drop, IR/Red spike, stuck signal, invalid flags) "
                        "to demonstrate that the LSTM responds to known-bad inputs.")
    p.add_argument("--demo-period", type=int, default=15,
                   help="Inject an anomaly event every N samples (default 15).")
    p.add_argument("--demo-run", type=int, default=3,
                   help="Number of consecutive samples each anomaly event lasts (default 3).")
    p.add_argument("--format", choices=["table", "csv"], default="table",
                   help="Output format: 'table' is human-readable with color, "
                        "'csv' is machine-parseable.")
    p.add_argument("--no-color", action="store_true",
                   help="Disable ANSI color in table output.")
    p.add_argument("--debug-raw", action="store_true",
                   help="Echo raw incoming serial lines to stderr (and reasons "
                        "for any dropped/malformed frames). Use this if "
                        "--source serial appears to produce no output.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    try:
        run(parse_args())
    except KeyboardInterrupt:
        print("\n# interrupted", file=sys.stderr)
