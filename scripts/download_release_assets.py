"""Download the newest asset-bearing private release using the Git credential."""

from pathlib import Path
import subprocess
import sys

import requests


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "release-assets"
REPO = "st786312-a11y/locore-playground"


def credential() -> str:
    result = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        text=True,
        capture_output=True,
        check=True,
    )
    for line in result.stdout.splitlines():
        if line.startswith("password="):
            return line.removeprefix("password=")
    raise RuntimeError("No GitHub credential found")


def main() -> None:
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {credential()}",
        "User-Agent": "locore-local-setup",
    })
    response = session.get(f"https://api.github.com/repos/{REPO}/releases", params={"per_page": 100}, timeout=30)
    response.raise_for_status()
    release = next((release for release in response.json()
                    if {"SHA256SUMS.txt"}.issubset({asset["name"] for asset in release["assets"]})
                    and any(asset["name"].startswith("locore-assets-") for asset in release["assets"])), None)
    if release is None:
        raise RuntimeError("No release contains the LOCORE asset archives and checksum manifest")
    print(f"Using asset release: {release['tag_name']}", flush=True)
    assets = release["assets"]
    assets.sort(key=lambda asset: (asset["name"] != "SHA256SUMS.txt", asset["name"]))
    DEST.mkdir(exist_ok=True)
    for asset in assets:
        name = asset["name"]
        path = DEST / name
        size = asset["size"]
        if path.exists() and path.stat().st_size == size:
            print(f"Already downloaded: {name}", flush=True)
            continue
        print(f"Downloading {name} ({size / 1e9:.2f} GB)", flush=True)
        with session.get(
            asset["url"],
            headers={"Accept": "application/octet-stream"},
            stream=True,
            timeout=(30, 120),
        ) as download:
            download.raise_for_status()
            with path.with_suffix(path.suffix + ".part").open("wb") as output:
                for chunk in download.iter_content(1024 * 1024):
                    if chunk:
                        output.write(chunk)
        part = path.with_suffix(path.suffix + ".part")
        if part.stat().st_size != size:
            raise RuntimeError(f"Unexpected size for {name}: {part.stat().st_size} != {size}")
        part.replace(path)
        print(f"Downloaded: {name}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
