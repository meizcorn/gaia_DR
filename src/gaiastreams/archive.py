"""Authenticated access to the ESA Gaia archive (TAP+).

Credentials live outside the repository in ``~/.gaia_credentials`` (line 1 user, line 2
password, chmod 600), or wherever ``$GAIA_CREDENTIALS`` points. They are passed straight to
astroquery and never read or logged here.
"""

from __future__ import annotations

import logging
import os
import socket
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from astroquery.gaia import Gaia

log = logging.getLogger(__name__)
T = TypeVar("T")

CREDENTIALS = Path(os.environ.get("GAIA_CREDENTIALS", "~/.gaia_credentials")).expanduser()

_logged_in = False


def _unauthorized(exc: Exception) -> bool:
    return "401" in str(exc) or getattr(exc, "code", None) == 401


def retry(fn: Callable[[], T], tries: int = 5, wait: float = 10.0) -> T:
    """Call ``fn`` with exponential backoff; the archive drops connections under load.

    An HTTP 401 means the archive session expired: log in again before the next attempt.
    """
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - network stack raises many types
            if attempt == tries:
                raise
            delay = wait * 2 ** (attempt - 1)
            log.warning("archive call failed (%s: %s); retry %d/%d in %.0fs",
                        type(exc).__name__, exc, attempt, tries - 1, delay)
            time.sleep(delay)
            if _unauthorized(exc) and _logged_in:
                log.warning("session expired; logging in again")
                login(force=True)
    raise AssertionError("unreachable")


def login(force: bool = False) -> type[Gaia]:
    """Log in once per process (or again with ``force``) and return the Gaia handle."""
    global _logged_in
    if force:
        _logged_in = False
    if not _logged_in:
        if not CREDENTIALS.exists():
            raise FileNotFoundError(
                f"{CREDENTIALS} not found: create it with your Gaia archive user and password"
            )
        retry(lambda: Gaia.login(credentials_file=str(CREDENTIALS)))
        _logged_in = True
    return Gaia


def columns(table: str) -> list[str]:
    gaia = login()
    return [c.name for c in retry(lambda: gaia.load_table(table)).columns]


def query(adql: str, name: str | None = None, timeout: float = 300.0, upload=None,
          upload_name: str = "upload"):
    """Run an async ADQL job and return an astropy Table.

    A dropped or stalled result download (``timeout`` seconds without data) is retried without
    re-running the query; a job that failed on the server (e.g. a transient database error) is
    resubmitted. Server-side jobs are deleted afterwards to keep the 20 GB account quota free.
    ``upload`` (an astropy Table) is sent as ``tap_upload.<upload_name>``.
    """
    gaia = login()
    socket.setdefaulttimeout(timeout)

    def launch():
        if upload is None:
            return gaia.launch_job_async(adql, name=name, background=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{upload_name}.xml"
            upload.write(path, format="votable")
            return gaia.launch_job_async(adql, name=name, background=True,
                                         upload_resource=str(path),
                                         upload_table_name=upload_name)

    def run_job():
        job = retry(launch)
        log.info("job %s submitted", job.jobid)
        try:
            # a job that failed server-side (phase ERROR) cannot be re-downloaded: resubmit it
            return retry(job.get_results, tries=3), job.jobid
        finally:
            try:
                gaia.remove_jobs([job.jobid])
            except Exception as exc:  # noqa: BLE001 - cleanup is best effort
                log.warning("could not delete job %s: %s", job.jobid, exc)

    table, _ = retry(run_job, tries=3, wait=30.0)
    return table


# Columns kept at full precision when downcasting; everything else float64 -> float32.
_KEEP_F64 = {"ra", "dec", "l", "b"}


def query_to_parquet(adql: str, path: Path, name: str | None = None,
                     downcast: bool = False) -> int:
    """Run ``adql`` and write the result atomically to ``path``; returns the row count."""
    df = query(adql, name=name).to_pandas()
    df.columns = [c.lower() for c in df.columns]
    if downcast:
        for c in df.columns:
            if df[c].dtype == "float64" and c not in _KEEP_F64:
                df[c] = df[c].astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(path)
    return len(df)
