"""Public GEO companion files and an optional local raw directory."""
from pathlib import Path
from urllib.request import Request, urlopen

from tqdm import tqdm


BASE = "https://ftp.ncbi.nlm.nih.gov/geo"
SERIES = f"{BASE}/series/GSE164nnn/GSE164378/suppl"
FILES = {
    "metadata": (SERIES, "GSE164378_sc.meta.data_3P.csv.gz"),
    "panel": (SERIES, "GSE164378_Antibody_HTO_info.xlsx"),
}
for view, accession, stem in (
    ("rna", "GSM5008737", "RNA_3P"),
    ("adt", "GSM5008738", "ADT_3P"),
):
    for part, extension in (("barcodes", "tsv.gz"), ("features", "tsv.gz"), ("matrix", "mtx.gz")):
        FILES[f"{view}_{part}"] = (
            f"{BASE}/samples/GSM5008nnn/{accession}/suppl",
            f"{accession}_{stem}-{part}.{extension}",
        )


def resolve_raw(directory):
    paths = {}
    for key, (_, filename) in FILES.items():
        path = Path(directory) / filename
        if not path.is_file() and path.suffix == ".gz":
            path = path.with_suffix("")
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing {filename} in {directory}. Run the download command.")
        paths[key] = path
    return paths


def download(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for url, filename in FILES.values():
        path = directory / filename
        if path.is_file() and path.stat().st_size:
            continue
        partial = path.with_name(path.name + ".part")
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "CCA-reproduction/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with urlopen(Request(f"{url}/{filename}", headers=headers), timeout=120) as response:
            if response.status != 206:
                offset = 0
            elif not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise OSError(f"Unexpected byte offset for {filename}")
            length = response.headers.get("Content-Length")
            total = int(length) + offset if length else None
            with open(partial, "ab" if offset else "wb") as target, tqdm(
                desc=filename, total=total, initial=offset, unit="B", unit_scale=True
            ) as bar:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    target.write(chunk)
                    bar.update(len(chunk))
            if total is not None and partial.stat().st_size != total:
                raise OSError(f"Incomplete download for {filename}")
        with partial.open("rb") as handle:
            signature = handle.read(2)
        if signature != (b"PK" if path.suffix == ".xlsx" else b"\x1f\x8b"):
            raise ValueError(f"Downloaded content is not a valid {path.suffix} file: {partial}")
        partial.replace(path)
