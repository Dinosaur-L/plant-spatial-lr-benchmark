"""Fetch and verify the exact upstream scoring implementations."""

from argparse import ArgumentParser
import csv
from hashlib import sha1, sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import tarfile
from urllib.request import Request, urlopen
from zipfile import ZipFile


ANALYSIS = Path(__file__).resolve().parent
CONFIG = ANALYSIS.parent / "config"
CCC_COMMIT = "ec019312d2b1dba1d339ce125b607eeb16fcbe7b"
CCC_SHA256 = "b04a2789e01057ff71020bd3a45e559769157836e88aae4015c77392fbc47c49"
CHAT_COMMIT = "d730afde0ea1ea52f6f48c51dfcd16ddd306ecc8"
COMMOT_URL = ("https://files.pythonhosted.org/packages/cf/f3/a02867bef8dac906e6eaa2842e60ef38aa482a2cee9d32f92aadd754949c/"
              "commot-0.0.3.tar.gz")
COMMOT_SHA256 = "f31e73cbc65058598fbde5f22c9ebc7d0b9466793a5729342d3192dbda599bd9"
COMMOT_MODULE_SHA256 = "82006d4bd9eb7665dd9c35788c574fd6db53f9c27fc4478ea92f5165f375ecb9"


def download(url):
    request = Request(url, headers={"User-Agent": "plant-spatial-benchmark-reproduction"})
    with urlopen(request, timeout=45) as response:
        return response.read()


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def plantccc(path):
    if path is None:
        url = f"https://codeload.github.com/z-d-z/PlantCCC/zip/{CCC_COMMIT}"
        with ZipFile(BytesIO(download(url))) as archive:
            candidates = [n for n in archive.namelist()
                          if PurePosixPath(n).name in {"CCC_get_plant_optimized.py", "PlantCCC.py"}]
            matches = [data for name in candidates if sha256(data := archive.read(name)).hexdigest() == CCC_SHA256]
        if len(matches) != 1:
            raise ValueError("The PlantCCC source matching the archived SHA-256 was not found.")
        code = matches[0]
    else:
        code = path.read_bytes()
    if sha256(code).hexdigest() != CCC_SHA256:
        raise ValueError("The PlantCCC source differs from the archived upstream commit.")
    save(ANALYSIS / "plantccc" / "PlantCCC_ec019312.py", code)
    print(f"Verified PlantCCC {CCC_COMMIT}.")


def plantcellchat(path):
    url = f"https://codeload.github.com/mrliuw/PlantCellChat/zip/{CHAT_COMMIT}"
    content = path.read_bytes() if path is not None else download(url)
    prefix = f"PlantCellChat-{CHAT_COMMIT}"
    target = ANALYSIS / "plantcellchat" / prefix
    with (CONFIG / "plantcellchat_source_verification.csv").open(encoding="utf-8-sig", newline="") as verified:
        catalogue = list(csv.DictReader(verified))
    with ZipFile(BytesIO(content)) as archive:
        for row in catalogue:
            relative = row["path"]
            code = archive.read(f"{prefix}/{relative}")
            blob_header = f"blob {len(code)}\0".encode("ascii")
            if sha1(blob_header + code).hexdigest() != row["Git_blob_SHA1"]:
                raise ValueError(f"The PlantCellChat Git blob differs at {relative}.")
            save(target / relative, code)
    print(f"Verified {len(catalogue)} PlantCellChat R sources at {CHAT_COMMIT}.")


def commot(path):
    content = path.read_bytes() if path is not None else download(COMMOT_URL)
    if sha256(content).hexdigest() != COMMOT_SHA256:
        raise ValueError("The COMMOT source archive does not match the archived release.")
    target = ANALYSIS / "commot" / "upstream"
    with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
        for item in archive.getmembers():
            parts = PurePosixPath(item.name).parts
            if len(parts) < 3 or parts[:2] != ("commot-0.0.3", "commot") or not item.isfile():
                continue
            if any(part in (".", "..") or ":" in part or "\\" in part for part in parts[2:]):
                raise ValueError(f"Invalid path in COMMOT source release: {item.name}")
            with archive.extractfile(item) as member:
                save(target.joinpath(*parts[1:]), member.read())
    code = (target / "commot/tools/_spatial_communication.py").read_bytes()
    if sha256(code).hexdigest() != COMMOT_MODULE_SHA256:
        raise ValueError("The COMMOT scoring module differs from the archived release.")
    print("Verified the COMMOT 0.0.3 source release and scoring module.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("plantccc", "plantcellchat", "commot"))
    parser.add_argument("--archive", type=Path, help="Use a local upstream archive, or the pinned .py file for PlantCCC.")
    args = parser.parse_args()
    {"plantccc": plantccc, "plantcellchat": plantcellchat, "commot": commot}[args.method](args.archive)
