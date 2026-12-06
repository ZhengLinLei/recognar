"""Dataset registry and downloader. NEVER run in CI; datasets are not committed.

    python -m eval.datasets.download --list
    python -m eval.datasets.download mot17 --dest eval/datasets/MOT17 --yes

Without ``--yes`` it only prints what would be downloaded and the terms. Datasets that need
registration, an application or a manual (Google Drive / Baidu) download only print
instructions. Check each licence before use: most re-ID / face datasets are research-only.
Downloads land in ``eval/datasets/<name>/`` which is git-ignored.
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    name: str
    description: str
    homepage: str
    urls: tuple[str, ...]
    """Direct download URLs; empty = manual download only."""

    size: str
    license: str
    registration: str
    loader: str
    notes: str = ""


DATASETS: dict[str, DatasetInfo] = {
    d.name: d
    for d in (
        DatasetInfo(
            name="market1501",
            description="Person re-ID: 1,501 identities, 6 cameras, 32,668 boxes",
            homepage="https://zheng-lab-anu.github.io/Project/project_reid.html",
            urls=(),
            size="~145 MB zip",
            license="No explicit licence; authors ask for citation. Treat as research-only.",
            registration="No (manual download from the Google Drive / Baidu links on the homepage)",
            loader="eval.datasets.folder.load_market1501",
            notes="Alternatives if unavailable: MSMT17 (signed agreement), CUHK03 (request). "
            "DukeMTMC-reID was withdrawn by its authors: do not use.",
        ),
        DatasetInfo(
            name="lfw",
            description="Face verification: 13,233 images, 5,749 people, 6,000 pairs",
            homepage="http://vis-www.cs.umass.edu/lfw/",
            urls=(  # scikit-learn's figshare mirror (the UMass site was down on 2026-12-09)
                "https://ndownloader.figshare.com/files/5976018",  # lfw.tgz
                "https://ndownloader.figshare.com/files/5976006",  # pairs.txt
            ),
            size="~173 MB tgz",
            license="No explicit licence; research use, images are of public figures "
            "collected from the web. Biometric data: keep local.",
            registration="No",
            loader="eval.datasets.lfw.load_lfw_pairs",
            notes="Saturated benchmark (SOTA > 99.8%); use for smoke tests and threshold "
            "sanity, prefer IJB-B/C (application required) for FAR=1e-4 numbers.",
        ),
        DatasetInfo(
            name="mot17",
            description="Multi-object tracking: 7 train + 7 test sequences (x3 detectors)",
            homepage="https://motchallenge.net/data/MOT17/",
            urls=("https://motchallenge.net/data/MOT17.zip",),
            size="5.5 GB (labels only: MOT17Labels.zip, 9.7 MB)",
            license="CC BY-NC-SA 3.0 (non-commercial); some sequences carry extra terms "
            "from their original source",
            registration="No for download (test-set evaluation server is closed)",
            loader="eval.datasets.mot.MotSequence",
        ),
        DatasetInfo(
            name="mot20",
            description="Crowded-scene tracking: 4 train + 4 test sequences",
            homepage="https://motchallenge.net/data/MOT20/",
            urls=("https://motchallenge.net/data/MOT20.zip",),
            size="~5 GB",
            license="CC BY-NC-SA 3.0 (non-commercial)",
            registration="No for download",
            loader="eval.datasets.mot.MotSequence",
        ),
        DatasetInfo(
            name="dogfacenet",
            description="Dog individual re-ID (faces): 8,363 images of 1,393 dogs",
            homepage="https://zenodo.org/records/12578449",
            urls=(
                "https://zenodo.org/records/12578449/files/DogFaceNet_224resized.zip?download=1",
            ),
            size="75.6 MB (224x224 set, md5 010c207e202bb499039452aa7363b015); "
            "large 1.8 GB, aligned 2.1 GB",
            license="CC BY 4.0",
            registration="No",
            loader="eval.datasets.folder.load_folder_dataset (after_4_bis/<dog_id>/*.jpg)",
            notes="Pet-specific evaluation lives in eval/pet/ (WP-D).",
        ),
        DatasetInfo(
            name="mpdd",
            description="Multi-pose Dog Dataset: 1,657 whole-body images of 192 dogs",
            homepage="https://data.mendeley.com/datasets/v5j6m8dzhv/1",
            urls=(),
            size="29.8 MB (MPDD.zip, sha256 "
            "6c800c1b4aa67629544dec7444dee85bc57781abde1ae1d077ea9ef1804284cd)",
            license="CC BY 4.0",
            registration="No (download from the Mendeley page; it refuses scripted requests)",
            loader="eval.datasets.folder.load_folder_dataset",
            notes="Whole-body, several poses per dog: the closest match to the pet finder.",
        ),
        DatasetInfo(
            name="petface",
            description="Animal identification: 257k individuals, 13 families (ECCV 2024)",
            homepage="https://dahlian00.github.io/PetFacePage/",
            urls=(),
            size="large (see homepage)",
            license="Non-commercial research only",
            registration="Yes (application form)",
            loader="eval.datasets.folder.load_folder_dataset",
        ),
    )
}


def describe(info: DatasetInfo) -> str:
    return "\n".join(
        [
            f"{info.name}: {info.description}",
            f"  homepage:     {info.homepage}",
            f"  urls:         {', '.join(info.urls) or '(manual download)'}",
            f"  size:         {info.size}",
            f"  licence:      {info.license}",
            f"  registration: {info.registration}",
            f"  loader:       {info.loader}",
            *([f"  notes:        {info.notes}"] if info.notes else []),
        ]
    )


def _extract(archive: Path, dest: Path) -> None:
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            tf.extractall(dest, filter="data")


def download(info: DatasetInfo, dest: Path, extract: bool = True) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for url in info.urls:
        target = dest / (url.rstrip("/").split("/")[-1] or "download")
        if not target.exists():
            print(f"downloading {url} -> {target}")
            with urllib.request.urlopen(url) as resp, target.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
        if extract:
            _extract(target, dest)
        out.append(target)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Recognar evaluation dataset downloader")
    p.add_argument("name", nargs="?", choices=sorted(DATASETS))
    p.add_argument("--list", action="store_true")
    p.add_argument("--dest", type=Path, default=None)
    p.add_argument("--yes", action="store_true", help="accept the terms and download")
    args = p.parse_args(argv)
    if args.list or args.name is None:
        for info in DATASETS.values():
            print(describe(info), end="\n\n")
        return 0
    info = DATASETS[args.name]
    print(describe(info))
    if not info.urls:
        print("\nManual download only: follow the homepage instructions.")
        return 1
    if not args.yes:
        print("\nRe-run with --yes to accept the licence above and download.")
        return 1
    download(info, args.dest or DATASETS_DIR / info.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
