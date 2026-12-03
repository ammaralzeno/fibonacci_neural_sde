"""Read measurements from CSV staging files or one verified, compressed archive."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import zipfile

import pandas as pd

ARCHIVE = 'measurements.zip'


@contextmanager
def csv_stream(root, relative):
    root = Path(root)
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Measurement paths must be relative to the run')
    path = root / relative
    if path.is_file():
        with path.open('rb') as stream:
            yield stream
    else:
        with zipfile.ZipFile(root / ARCHIVE) as archive:
            with archive.open(relative.as_posix()) as stream:
                yield stream


def read_csv(root, relative, **kwargs):
    with csv_stream(root, relative) as stream:
        return pd.read_csv(stream, **kwargs)


def csv_chunks(root, relative, **kwargs):
    with csv_stream(root, relative) as stream:
        yield from pd.read_csv(stream, chunksize=100000, **kwargs)


def consolidate_csvs(root):
    """Atomically archive CSVs, verify CRCs, then remove their loose copies.

    Checkpoints, trajectory arrays, predictions and manifests are never removed.
    Existing archived entries survive subsequent report rebuilds.
    """
    root = Path(root).resolve()
    files = [p for p in root.rglob('*.csv') if not p.is_symlink()]
    if not files:
        return root / ARCHIVE
    for path in files:
        path.resolve().relative_to(root)
    snapshots = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    members = {p.relative_to(root).as_posix() for p in files}
    target = root / ARCHIVE
    temporary = root / 'measurements.pending.zip'
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=1, allowZip64=True) as output:
            if target.exists():
                with zipfile.ZipFile(target) as previous:
                    for item in previous.infolist():
                        if item.filename not in members:
                            with previous.open(item) as source, output.open(item.filename, 'w', force_zip64=True) as dest:
                                shutil.copyfileobj(source, dest, 1024 * 1024)
            for path in files:
                output.write(path, path.relative_to(root).as_posix())
        with zipfile.ZipFile(temporary) as check:
            bad = check.testzip()
            if bad:
                raise ValueError(f'Archive verification failed: {bad}')
        for path, expected in snapshots.items():
            if (path.stat().st_size, path.stat().st_mtime_ns) != expected:
                raise ValueError(f'Measurement changed during archiving: {path}')
        temporary.replace(target)
        for path in files:
            path.resolve().relative_to(root)
            path.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()
    return target
