#!/usr/bin/env python3
"""
realtime_inference.py
===========================
Consumes Zeek DNS JSON lines from a Redis list (filled by
configs/redis-shipper.py), builds rolling windows per (SLD, src_ip),
scores them with a trained LightGBM classifier, and alerts on tunnel detections.

Architecture : LightGBM classifier flags a window

Usage:
    python realtime_inference.py \
        --redis-host localhost --redis-port 6379 --redis-queue zeek_dns_queue \
        --model models/lgbm_classifier.pkl \
        --window-s 60 --eval-every-s 5 \
        --threshold 0.85 \
        --alert-log data/alert.log \
        --db-url postgresql://gundala:secret@localhost/gundala

Stats printed every eval cycle:
    qps              queries processed per second by the tail loop
    ingestion_lag    capture -> add(): Zeek packet ts to the row entering the
                     window engine. Spans Zeek, Redis, the log file and this
                     process, and includes clock skew if Zeek runs on another
                     host. Wall clock.

    Inference latency (monotonic clock, measured entirely inside this process,
    counted once per row: the first cycle in which the row is scored):
        e2e          line popped from Redis -> model finished scoring it
        prequeue     line read -> add()  (uid pairing wait)
        wait         add() -> start of the eval cycle that scored it
                     (also includes time spent in a bucket below the
                     min-queries threshold before it became scoreable)
        compute      eval cycle start -> predict_proba done (per cycle)
        unscored     rows evicted from the window without ever being scored
    Inference stats are emitted by _report_stats, which runs before scoring in
    each cycle, so they describe the rows scored in the previous cycle.

Each alert includes:
    pipeline_latency   Zeek ts of the oldest query in the window -> alert
    detection_latency  oldest query's add() time -> alert (in-process only)
"""

import math

import argparse
import json
import os
import pickle
import sys
import threading
import time
import traceback
from collections import defaultdict, deque
from datetime import datetime, timezone

import pandas as pd
import psycopg
import redis

from importlib.util import spec_from_file_location, module_from_spec

sys.path.append(os.path.dirname(__file__))


def _load(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HERE = os.path.dirname(__file__)
parsemod = _load("parsemod", os.path.join(HERE, "01_parse_logs.py"))
featmod  = _load("featmod",  os.path.join(HERE, "02_extract_features.py"))

from gundala_db import init_schema, resolve_db_url  # noqa: E402


# ---------------------------------------------------------------------------
# Consume lines from the Redis list filled by configs/redis-shipper.py
# ---------------------------------------------------------------------------

def redis_lines(host, port, db, queue):
    """Yield raw JSON lines popped (FIFO) from a Redis list; reconnects on errors.

    The shipper RPUSHes, so BLPOP returns lines in arrival order.
    """
    r = redis.Redis(host=host, port=port, db=db, decode_responses=True)
    while True:
        try:
            item = r.blpop(queue, timeout=1)
        except redis.exceptions.ConnectionError as e:
            print(f"[redis-error] {e}; retrying in 2s", file=sys.stderr, flush=True)
            time.sleep(2)
            continue
        if item is None:
            continue
        yield item[1]


# ---------------------------------------------------------------------------
# Streaming Zeek JSON parser
# ---------------------------------------------------------------------------

def _obj_to_row(obj):
    return {
        "timestamp": datetime.fromtimestamp(obj["ts"], tz=timezone.utc),
        "src_ip":    obj.get("id.orig_h", ""),
        "qname":     parsemod.normalize_qname(obj.get("query", "")),
        "qtype":     obj.get("qtype_name", str(obj.get("qtype", ""))),
        "rcode":     obj.get("rcode_name", str(obj.get("rcode", ""))),
        "answers":   list(obj.get("answers") or []),
        "ttls":      [int(t) for t in (obj.get("TTLs") or [])],
        "proto":     obj.get("proto", "udp").upper(),
    }


def stream_zeek_dns(lines, flush_after_s=0.3):
    """Yield one row per DNS transaction from an iterable of Zeek JSON lines.

    Zeek emits two JSON lines per uid (query then response). We buffer by uid
    and emit when the pair completes. Entries with no matching response are
    flushed after flush_after_s so unanswered queries (e.g. NXDOMAIN
    with a single log entry) are not silently dropped.
    """
    FLUSH_AFTER_S = flush_after_s
    pending = {}  # uid -> (wall_time, row)

    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue

        uid = obj.get("uid", "")
        now = time.time()
        row = _obj_to_row(obj)
        # Inference ingress time. For a paired uid the first line's read time is
        # kept (prev below), so the pairing wait counts toward inference latency.
        row["_read_mono"] = time.monotonic()

        if uid and uid in pending:
            _, prev = pending.pop(uid)
            # Response entry wins for rcode/answers/ttls; keep query timestamp
            for k in ("rcode", "answers", "ttls"):
                if row[k]:
                    prev[k] = row[k]
            yield prev
        elif uid:
            pending[uid] = (now, row)
        else:
            yield row

        # Flush entries that never received a paired line
        stale = [u for u, (t, _) in pending.items() if now - t > FLUSH_AFTER_S]
        for u in stale:
            _, r = pending.pop(u)
            yield r


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pct(sorted_data, q):
    """Nearest-rank percentile of already-sorted data (q in 0..1)."""
    if not sorted_data:
        return 0.0
    idx = max(0, math.ceil(q * len(sorted_data)) - 1)
    return sorted_data[idx]


def _agg(data):
    """(mean, p50, p99) in seconds, or (None, None, None) when there are no
    samples, so the DB stores NULL (a gap) instead of a misleading 0."""
    if not data:
        return None, None, None
    s = sorted(data)
    return sum(s) / len(s), _pct(s, 0.50), _pct(s, 0.99)


def _summary_ms(data):
    """Return 'mean=.. p50=.. p99=.. max=.. (n=..)' in milliseconds."""
    if not data:
        return "n=0"
    s = sorted(data)
    mean = sum(s) / len(s)
    return (f"mean={mean*1000:.0f}ms p50={_pct(s, 0.50)*1000:.0f}ms "
            f"p99={_pct(s, 0.99)*1000:.0f}ms max={s[-1]*1000:.0f}ms (n={len(s)})")


def _read_sld_file(path):
    """Read a one-SLD-per-line text file, ignoring blank lines and # comments."""
    if not path or not os.path.exists(path):
        return set()
    with open(path) as f:
        return {l.strip().lower() for l in f if l.strip() and not l.startswith("#")}


# ---------------------------------------------------------------------------
# Sliding-window engine
# ---------------------------------------------------------------------------

class WindowEngine:
    def __init__(self, model_bundle, dictionary, allowlist,
                 window_s=300, eval_every_s=60, threshold=0.85, alert_log=None,
                 db_url=None, alert_cooldown_s=None):
        self.model     = model_bundle["model"]
        self.feat_cols = model_bundle["features"]
        self.dict      = dictionary
        self.window_s     = window_s
        self.alert_cooldown_s = window_s if alert_cooldown_s is None else alert_cooldown_s
        self.eval_every_s = eval_every_s
        self.threshold    = threshold
        self.buckets   = defaultdict(deque)
        self._lock     = threading.Lock()

        # QPS + ingestion-lag tracking (written by main thread, read by eval thread)
        self._rows_total        = 0
        self._rows_at_last_stat = 0
        self._t_last_stat       = time.time()
        self._lag_buf           = []

        # In-process inference latency (eval thread only, monotonic seconds)
        self._e2e_buf      = []
        self._prequeue_buf = []
        self._wait_buf     = []
        self._compute_buf  = []
        self._unscored     = 0
        self._e2e_over_400ms = 0   # cumulative since process start

        # Window stats for dashboard
        self._tunnel_windows = 0
        self._benign_windows = 0

        # Dedup (eval thread only): (sld, src_ip) -> (_added_mono of the newest
        # row, wall-clock time) of the last alert. Skip when no new rows since,
        # or when the last alert is younger than alert_cooldown_s.
        self._last_alerted = {}

        # Alert log
        self._alert_fh = None
        if alert_log:
            os.makedirs(os.path.dirname(alert_log) or ".", exist_ok=True)
            self._alert_fh = open(alert_log, "a", buffering=1)

        # PostgreSQL (opened lazily in eval thread; reconnects after failures)
        self._db_url   = db_url
        self._db_conn  = None
        self._reload_lists()   # fail fast on a bad DB URL; load lists before first cycle

        t = threading.Thread(target=self._eval_loop, daemon=True)
        t.start()

    # ------------------------------------------------------------------
    # DB helpers (eval thread only)
    # ------------------------------------------------------------------

    def _db(self):
        if self._db_conn is None or self._db_conn.closed:
            conn = psycopg.connect(self._db_url, connect_timeout=10)
            init_schema(conn)
            self._db_conn = conn
        return self._db_conn

    def _db_reset(self):
        if self._db_conn is not None:
            try:
                self._db_conn.close()
            except Exception:
                pass
        self._db_conn = None

    def _write_alert_db(self, ts, sld, src_ip, proba, query_count,
                        sample_query, pipeline_latency, detection_latency):
        conn = self._db()
        with conn.transaction():
            conn.execute(
                "INSERT INTO alerts "
                "(ts, sld, src_ip, tunnel_proba, query_count, sample_query, "
                " pipeline_latency, detection_latency) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                (ts, sld, src_ip, proba, query_count, sample_query,
                 pipeline_latency, detection_latency),
            )
            # first_seen preserved on conflict; last_seen + counters updated
            conn.execute(
                "INSERT INTO sld_summary (sld, first_seen, last_seen, alert_count, max_proba) "
                "VALUES (%s,%s,%s,1,%s) "
                "ON CONFLICT (sld) DO UPDATE SET last_seen=EXCLUDED.last_seen, "
                "alert_count=sld_summary.alert_count+1, "
                "max_proba=GREATEST(sld_summary.max_proba, EXCLUDED.max_proba)",
                (sld, ts, ts, proba),
            )

    def _write_stats_db(self, ts, qps, lat):
        conn = self._db()
        with conn.transaction():
            conn.execute(
                "INSERT INTO stats (ts, total_queries, qps, tunnel_windows, benign_windows, "
                " ingest_lag_mean, ingest_lag_p99, e2e_mean, e2e_p50, e2e_p95, e2e_p99, "
                " prequeue_p99, wait_p99, compute_s, scored_rows, unscored_rows, e2e_over_400ms) "
                "VALUES (%s,%s,%s,%s,%s, %s,%s,%s,%s,%s,%s, %s,%s,%s,%s,%s,%s)",
                (ts, self._rows_total, qps, self._tunnel_windows, self._benign_windows,
                 lat["ingest_lag_mean"], lat["ingest_lag_p99"],
                 lat["e2e_mean"], lat["e2e_p50"], lat["e2e_p95"], lat["e2e_p99"],
                 lat["prequeue_p99"], lat["wait_p99"], lat["compute_s"],
                 lat["scored_rows"], lat["unscored_rows"], lat["e2e_over_400ms"]),
            )


    # ------------------------------------------------------------------
    # Hot path (main thread)
    # ------------------------------------------------------------------

    def add(self, row):
        if "." not in row["qname"]:
            return
        sld, prefix = featmod.split_sld_prefix(row["qname"])
        if sld in self.allow:
            return
        row["sld"]    = sld
        row["prefix"] = prefix

        now = time.time()
        self._lag_buf.append(now - row["timestamp"].timestamp())
        self._rows_total += 1
        row["_added_at"]   = now                 # wall clock (alert latencies)
        row["_added_mono"] = time.monotonic()    # monotonic (inference latency)

        with self._lock:
            self.buckets[(sld, row["src_ip"])].append(row)

    # ------------------------------------------------------------------
    # Eval loop (daemon thread)
    # ------------------------------------------------------------------

    def _eval_loop(self):
        while True:
            time.sleep(self.eval_every_s)
            # A DB outage must not kill this thread: keep the previous lists,
            # keep scoring (alerts still reach stdout + alert log), and
            # reconnect on the next cycle.
            for step in (self._reload_lists, self._report_stats, self._run_evaluate):
                try:
                    step()
                except psycopg.Error as e:
                    print(f"[db-error] {step.__name__}: {e}", file=sys.stderr, flush=True)
                    self._db_reset()
                except Exception:
                    traceback.print_exc()

    def _report_stats(self):
        now     = time.time()
        elapsed = now - self._t_last_stat

        lag_buf, self._lag_buf = self._lag_buf, []

        delta = self._rows_total - self._rows_at_last_stat
        qps   = delta / max(elapsed, 1e-9)
        self._rows_at_last_stat = self._rows_total
        self._t_last_stat       = now

        e2e,      self._e2e_buf      = self._e2e_buf, []
        prequeue, self._prequeue_buf = self._prequeue_buf, []
        wait,     self._wait_buf     = self._wait_buf, []
        compute,  self._compute_buf  = self._compute_buf, []
        unscored, self._unscored     = self._unscored, 0

        self._e2e_over_400ms += sum(1 for x in e2e if x > 0.4)

        now_dt = datetime.now(tz=timezone.utc)
        ts = now_dt.isoformat(timespec="seconds")
        print(
            f"[stats] {ts}  qps={qps:.1f}  rows_total={self._rows_total:,}  "
            f"ingestion_lag  {_summary_ms(lag_buf)}",
            flush=True,
        )
        print(
            f"[infer] {ts}  e2e {_summary_ms(e2e)}  over_400ms_total={self._e2e_over_400ms:,}\n"
            f"[infer] {ts}    prequeue {_summary_ms(prequeue)}\n"
            f"[infer] {ts}    wait     {_summary_ms(wait)}\n"
            f"[infer] {ts}    compute  {_summary_ms(compute)}  unscored={unscored:,}",
            flush=True,
        )

        if self._db_url:
            lag_mean, _, lag_p99 = _agg(lag_buf)
            e2e_mean, e2e_p50, e2e_p99 = _agg(e2e)
            compute_mean, _, _ = _agg(compute)
            lat = {
                "ingest_lag_mean": lag_mean, "ingest_lag_p99": lag_p99,
                "e2e_mean": e2e_mean, "e2e_p50": e2e_p50,
                "e2e_p95": _pct(sorted(e2e), 0.95) if e2e else None,
                "e2e_p99": e2e_p99,
                "prequeue_p99": _agg(prequeue)[2], "wait_p99": _agg(wait)[2],
                "compute_s": compute_mean,
                "scored_rows": len(e2e), "unscored_rows": unscored,
                "e2e_over_400ms": self._e2e_over_400ms,
            }
            self._write_stats_db(now_dt, qps, lat)

    def _run_evaluate(self):
        t_eval_start = time.monotonic()
        now_ts = datetime.now(tz=timezone.utc)
        cutoff = now_ts.timestamp() - self.window_s

        with self._lock:
            for k, dq in list(self.buckets.items()):
                # add() only filters new rows; drop windows buffered before a
                while dq and dq[0]["timestamp"].timestamp() < cutoff:
                    if not dq.popleft().get("_scored"):
                        self._unscored += 1
                if not dq:
                    self.buckets.pop(k, None)
                    self._last_alerted.pop(k, None)
            snapshot = {k: list(dq) for k, dq in self.buckets.items() if len(dq) >= 5} # only score windows with >10 queries to reduce noise and speed up eval

        if not snapshot:
            return

        rows_to_score   = []
        keys            = []
        window_t_start  = []
        window_added_at = []
        window_newest   = []
        sample_queries  = []
        for (sld, ip), rows in snapshot.items():
            sub   = pd.DataFrame(rows)
            feats = featmod.aggregate_window(sub, self.dict)
            rows_to_score.append(feats)
            keys.append((sld, ip, len(rows)))
            window_t_start.append(min(r["timestamp"].timestamp() for r in rows))
            # Oldest query in the window (v1 used max = newest, contradicting the doc)
            window_added_at.append(min(r["_added_at"] for r in rows))
            window_newest.append(rows[-1]["_added_mono"])   # deque is in add() order
            sample_queries.append(rows[0]["qname"] if rows else "")

        X     = pd.DataFrame(rows_to_score, columns=self.feat_cols)
        proba = self.model.predict_proba(X)[:, 1]
        t_scored = time.monotonic()

        # Record latency once per row, on the first cycle that scores it.
        # Each deque is in add() order and a snapshot holds the whole deque, so
        # once a scored row is seen walking backwards, all older rows are scored.
        # The snapshot lists share row dicts with the deques, so _scored persists.
        self._compute_buf.append(t_scored - t_eval_start)
        for rows in snapshot.values():
            for r in reversed(rows):
                if r.get("_scored"):
                    break
                r["_scored"] = True
                read_t = r.get("_read_mono", r["_added_mono"])
                self._e2e_buf.append(t_scored - read_t)
                self._prequeue_buf.append(r["_added_mono"] - read_t)
                self._wait_buf.append(t_eval_start - r["_added_mono"])

        # Update window counters for dashboard
        for p in proba:
            if p >= self.threshold:
                self._tunnel_windows += 1
            else:
                self._benign_windows += 1

        now_s  = now_ts.timestamp()
        ts_str = now_ts.isoformat()
        db_ok  = bool(self._db_url)
        for (sld, ip, n), p, w_start, w_added, w_newest, sq in zip(
            keys, proba, window_t_start, window_added_at, window_newest, sample_queries
        ):
            is_blacklisted = sld in self._blacklist
            if p < self.threshold and not is_blacklisted:
                continue
            last = self._last_alerted.get((sld, ip))
            if last is not None and (last[0] == w_newest                       # no new queries
                                     or now_s - last[1] < self.alert_cooldown_s):  # cooldown
                continue
            self._last_alerted[(sld, ip)] = (w_newest, now_s)
            pipeline_latency_s  = now_s - w_start
            detection_latency_s = now_s - w_added
            line = (
                f"[ALERT] {ts_str}  sld={sld}  src={ip}  "
                f"queries_in_window={n}  tunnel_proba={p:.3f}  "
                f"pipeline_latency={pipeline_latency_s:.1f}s  "
                f"detection_latency={detection_latency_s:.1f}s"
            )
            print(line, flush=True)
            if self._alert_fh:
                self._alert_fh.write(line + "\n")
            if db_ok:
                try:
                    self._write_alert_db(
                        now_ts, sld, ip, float(p), n, sq,
                        pipeline_latency_s, detection_latency_s,
                    )
                except psycopg.Error as e:
                    # Skip DB for the rest of this cycle; alerts still go to log
                    print(f"[db-error] alert write: {e}", file=sys.stderr, flush=True)
                    self._db_reset()
                    db_ok = False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redis-host",   default="localhost")
    ap.add_argument("--redis-port",   type=int, default=6379)
    ap.add_argument("--redis-db",     type=int, default=0)
    ap.add_argument("--redis-queue",  default="zeek_dns_queue",
                    help="Redis list the shipper RPUSHes Zeek JSON lines onto")
    ap.add_argument("--model",        required=True,  help="Saved LightGBM .pkl bundle")
    ap.add_argument("--dictionary",   default="data/words_alpha.txt")
    ap.add_argument("--alert-log",    default="data/alert.log", help="Append alerts here")
    ap.add_argument("--db-url",       default=None,
                    help="PostgreSQL URL (default: $GUNDALA_DATABASE_URL). When set, alerts/stats "
                         "are stored there and user lists are read from it instead of files.")
    ap.add_argument("--window-s",     type=int,   default=300)
    ap.add_argument("--eval-every-s", type=int,   default=60)
    ap.add_argument("--threshold",    type=float, default=0.85)
    ap.add_argument("--alert-cooldown-s", type=float, default=None,
                    help="Min seconds between alerts for the same (SLD, src_ip) "
                         "(default: --window-s)")
    ap.add_argument("--flush-after-s", type=float, default=0.3,
                    help="Seconds to wait for a paired UID before flushing (default 0.3)")
    args = ap.parse_args()
    db_url = resolve_db_url(args.db_url)

    with open(args.model, "rb") as f:
        model_bundle = pickle.load(f)
    with open(args.dictionary) as f:
        dictionary = {w.strip().lower() for w in f if w.strip()}
    allow = set()
    if os.path.exists(args.allowlist):
        with open(args.allowlist) as f:
            allow = {w.strip().lower() for w in f
                     if w.strip() and not w.startswith("#")}

    eng = WindowEngine(
        model_bundle, dictionary, allow,
        window_s=args.window_s,
        eval_every_s=args.eval_every_s,
        threshold=args.threshold,
        alert_log=args.alert_log,
        db_url=db_url,
        alert_cooldown_s=args.alert_cooldown_s,
    )

    print(f"[+] Reading Redis {args.redis_host}:{args.redis_port}/{args.redis_db} "
          f"list '{args.redis_queue}' ... Ctrl-C to stop", flush=True)
    print(f"[+] Alerts  → {args.alert_log}", flush=True)
    if db_url:
        print(f"[+] DB      → {psycopg.conninfo.make_conninfo(db_url, password='***')}", flush=True)
    else:
        print("[+] DB      → disabled (file-mode lists, no GUI data)", flush=True)
    lines = redis_lines(args.redis_host, args.redis_port, args.redis_db, args.redis_queue)
    for row in stream_zeek_dns(lines, flush_after_s=args.flush_after_s):
        eng.add(row)


if __name__ == "__main__":
    main()
