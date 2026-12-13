"""Package reviewed, finished Codex exports supplied by the participant."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory


def finish(files):
    root = Path(__file__).resolve().parent
    log = root / "log.txt"
    contents = log.read_text(encoding="utf8")
    for label in [
        "SESSION START",
        "User Prompt:",
        "Agent Response Summary:",
        "Actions:",
        "Context:",
    ]:
        if label not in contents:
            raise ValueError("Log missing " + label)
    if not files or len(set(f.name for f in files)) != len(files):
        raise ValueError("Supply distinct session filenames")
    for f in files:
        if (
            f.suffix.lower() not in {".jsonl", ".txt", ".md", ".html", ".json", ".pdf"}
            or f.name in {"auth.json", "config.json", "log.txt"}
            or not f.is_file()
            or not f.stat().st_size
        ):
            raise ValueError("Expected a reviewed, nonempty session export")
    with TemporaryDirectory(dir=root) as folder:
        inner = Path(folder) / "agent-trace.zip"
        outer = Path(folder) / "chat_transcript.zip"
        for dest in [inner, outer]:
            if (root / dest.name).exists():
                raise FileExistsError(
                    "Move earlier " + dest.name + " aside before packaging"
                )
        with ZipFile(inner, "w", ZIP_DEFLATED) as archive:
            for f in files:
                archive.write(f, "agent-trace/codex/" + f.name)
        with ZipFile(inner) as archive:
            assert archive.testzip() is None and len(archive.namelist()) == len(files)
        with ZipFile(outer, "w", ZIP_DEFLATED) as archive:
            archive.write(log, log.name)
            archive.write(inner, inner.name)
        with ZipFile(outer) as archive:
            assert archive.testzip() is None and set(archive.namelist()) == {
                log.name,
                inner.name,
            }
            assert archive.read(inner.name) == inner.read_bytes()
        for p in [inner, outer]:
            p.rename(root / p.name)
        print(
            "Verified archive structure and integrity. Session relevance and redactions require human review."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reviewed",
        action="store_true",
        required=True,
        help="Exports have been closed, checked for relevance and redacted where needed",
    )
    parser.add_argument("files", nargs="+", type=Path)
    finish(parser.parse_args().files)
