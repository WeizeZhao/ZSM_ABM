"""Download country documentation from the WVS Wave 6 archive.

Install dependencies: python -m pip install requests beautifulsoup4
Run this file in Spyder, or use its command-line interface (--help).
Only public documentation is requested. Data Files are excluded by section.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import time
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

try:
    import requests
    from bs4 import BeautifulSoup, Tag
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. In the Python environment running this script, use:\n"
        "python -m pip install requests beautifulsoup4"
    ) from exc


# ============================ USER SETTINGS ============================
INDEX_URL = "https://worldvaluessurvey.org/AJDocumentation.jsp?CndWAVE=6"
OUTPUT_DIR = Path(__file__).resolve().parent / "documentation"
COUNTRIES = []  # Empty: all countries. Examples: ["China", "United States"].
INCLUDE_INTEGRATED = False  # Include the separate Integrated documentation entry.
LIST_ONLY = False  # True: inventory all links without downloading attachments.
WORKERS = 3
RETRIES = 3
CONNECT_TIMEOUT = 15
READ_TIMEOUT = 90
PAUSE_SECONDS = 0.4  # Pause between requests within each worker.
# =======================================================================


LOG = logging.getLogger("wvs6_documents")
DATA_SECTION = "datafiles"
DOWNLOAD_CALL = re.compile(
    r"\b(DocDownload(?:License)?)\s*\(\s*['\"]?(\d+)", re.I
)
FILE_SUFFIXES = {
    "pdf_lnk": ".pdf", "doc_lnk": ".doc", "docx_lnk": ".docx",
    "xls_lnk": ".xls", "xlsx_lnk": ".xlsx", "zip_lnk": ".zip",
    "ppt_lnk": ".ppt", "pptx_lnk": ".pptx", "txt_lnk": ".txt",
}
MANIFEST_FIELDS = [
    "country_id", "country", "section", "document_id", "title", "status",
    "relative_path", "bytes", "sha256", "download_url", "resolved_url",
    "content_type", "server_filename", "error", "updated_utc",
]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm(text):
    return re.sub(r"[^a-z0-9]+", "", text.casefold())


def clean_name(text, limit=105):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    text = re.sub(r"\s+", "_", text).strip(" ._") or "document"
    if re.match(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", text, re.I):
        text = "_" + text
    return text[:limit].rstrip(" .")


def within(root, relative):
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Path outside output directory: {relative}")
    return result


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def save_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def text_html(response):
    # WVS pages explicitly declare UTF-8 even when the HTTP charset differs.
    encoding = "utf-8" if re.search(
        br"charset\s*=\s*[\"']?utf-8", response.content[:4096], re.I
    ) else response.encoding or "utf-8"
    return response.content.decode(encoding, errors="replace")


def hidden_fields(soup):
    return {
        tag["name"]: tag.get("value", "")
        for tag in soup.select('form[name="Datos"] input[type="hidden"][name]')
    }


class Client:
    """A separate visitor session is maintained for each country worker."""

    def __init__(self, args):
        self.args = args
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/130.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        })
        self.base = urljoin(args.index_url, "/")

    def close(self):
        self.session.close()

    def request(self, method, url, **kwargs):
        time.sleep(self.args.pause)
        response = self.session.request(
            method, url, timeout=(self.args.connect_timeout, self.args.read_timeout),
            **kwargs,
        )
        try:
            response.raise_for_status()
        except Exception:
            response.close()
            raise
        return response

    def initialize(self):
        # The outer page sets the public JSESSIONID visitor cookie.
        with self.request("GET", urljoin(self.base, "WVSDocumentationWV6.jsp")):
            pass

    def page(self, url, data=None):
        error = None
        for attempt in range(self.args.retries):
            try:
                with self.request(
                    "POST" if data is not None else "GET", url, data=data,
                    headers={"Referer": self.args.index_url},
                ) as response:
                    html = text_html(response)
                if not html.strip():
                    raise ValueError("The server returned an empty HTML page.")
                return html
            except (requests.RequestException, ValueError) as exc:
                error = exc
                if attempt + 1 < self.args.retries:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Could not load {url}: {error}") from error


def parse_countries(html, include_integrated=False):
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="gridsmpl")
    if table is None:
        raise ValueError("Country table #gridsmpl was not found; check the website layout.")
    countries = []
    for row in table.find_all("tr", id=True):
        country_id = row["id"]
        if not country_id.isdigit() or (country_id == "0" and not include_integrated):
            continue
        countries.append({
            "country_id": country_id, "country": row.get_text(" ", strip=True),
        })
    if not countries:
        raise ValueError("No country entries were found.")
    return countries, hidden_fields(soup)


def link_suffix(tag, title):
    suffix = Path(title).suffix.lower()
    if re.fullmatch(r"\.[a-zA-Z0-9]{1,6}", suffix or ""):
        # Version suffixes such as .1 are not filename extensions.
        if re.search(r"[a-z]", suffix):
            return suffix
    for css in tag.get("class", []):
        if css in FILE_SUFFIXES:
            return FILE_SUFFIXES[css]
    return ".bin"


def parse_documents(html, country, base):
    soup = BeautifulSoup(html, "html.parser")
    container = soup.find(id="FICHA")
    if container is None:
        raise ValueError("Document container #FICHA was not found.")
    title = container.find(class_="SMPApartado")
    if country["country_id"] != "0" and (
        title is None or norm(title.get_text(" ", strip=True)) != norm(country["country"])
    ):
        raise ValueError("The returned country page did not match the selected country.")
    section = ""
    records = []
    seen = set()
    for element in container.descendants:
        if not isinstance(element, Tag):
            continue
        if "SMPApartado2" in element.get("class", []):
            section = element.get_text(" ", strip=True)
        if element.name != "a":
            continue
        action = " ".join([element.get("onclick", ""), element.get("href", "")])
        match = DOWNLOAD_CALL.search(action)
        href = element.get("href", "")
        is_direct = any(css.endswith("_lnk") for css in element.get("class", []))
        if not match and not (is_direct and href and not href.lower().startswith("javascript:")):
            continue
        if not section:
            raise ValueError("A download was found outside a labelled section; refusing to guess.")
        document_id = match.group(2) if match else hashlib.sha256(href.encode()).hexdigest()[:12]
        key = (section, document_id)
        if key in seen:
            continue
        seen.add(key)
        licensed = bool(match and match.group(1).casefold().endswith("license"))
        download_url = urljoin(base, "AJDownload.jsp") if match else urljoin(base, href)
        if urlparse(download_url).scheme not in {"https", "http"}:
            raise ValueError("A non-HTTP download link was encountered.")
        status = "pending"
        if norm(section) == DATA_SECTION:
            status = "excluded_data_files"
        elif licensed:
            status = "requires_license"
        title_text = element.get_text(" ", strip=True) or f"Document_{document_id}"
        records.append({
            **country, "section": section, "document_id": document_id,
            "title": title_text, "status": status, "download_url": download_url,
            "suffix": link_suffix(element, title_text), "direct": not bool(match),
            "form": hidden_fields(soup), "relative_path": "", "bytes": 0,
            "sha256": "", "resolved_url": "", "content_type": "",
            "server_filename": "", "error": "", "updated_utc": now(),
        })
    if not records:
        raise ValueError("No attachment links were found; check the page before proceeding.")
    return records


def target_path(root, record):
    country_dir = clean_name(f'{record["country_id"]}_{record["country"]}', 48)
    section_dirs = {
        "questionnaire": "Questionnaire",
        "samplingmethodology": "Sampling_Methodology",
        "codebookresults": "Codebook_Results",
    }
    section_dir = section_dirs.get(norm(record["section"]), clean_name(record["section"], 35))
    suffix = record["suffix"]
    title = record["title"]
    if title.lower().endswith(suffix):
        title = title[:-len(suffix)]
    prefix = f'F{int(record["document_id"]):08d}' if record["document_id"].isdigit() else record["document_id"]
    filename = f"{prefix}-{clean_name(title, 96)}{suffix}"
    return within(root, Path(country_dir) / section_dir / filename)


def validate_file(path, suffix, content_type=""):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("The downloaded file is empty.")
    with path.open("rb") as stream:
        start = stream.read(4096).lstrip()
    if not start:
        raise ValueError("The server returned whitespace instead of a document.")
    if start.lower().startswith((b"<!doctype html", b"<html", b"<form")):
        raise ValueError("The server returned an HTML page instead of a document.")
    if suffix == ".pdf" and b"%PDF-" not in start[:1024]:
        raise ValueError("The response is not a PDF file.")
    if suffix in {".zip", ".docx", ".xlsx", ".pptx"} and not zipfile.is_zipfile(path):
        raise ValueError("The response is not a valid ZIP/Office Open XML file.")
    if suffix in {".doc", ".xls", ".ppt"} and not (
        start.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
        or start.startswith(b"PK") or start.startswith(b"{\\rtf")
    ):
        raise ValueError("The response does not have a recognized Office file signature.")
    if "text/html" in content_type.lower():
        raise ValueError("The download endpoint returned an HTML response.")


def attachment_filename(header):
    match = re.search(r"filename\*\s*=\s*UTF-8''([^;]+)", header, re.I)
    if match:
        return unquote(match.group(1).strip().strip('"'))
    match = re.search(r'filename\s*=\s*(?:"([^\"]+)"|([^;]+))', header, re.I)
    return (match.group(1) or match.group(2)).strip() if match else ""


def download_one(client, root, record, old):
    record = dict(record)
    target = target_path(root, record)
    record["relative_path"] = target.relative_to(root).as_posix()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Completed files are reused only when their content and saved checksum agree.
    if target.exists():
        try:
            validate_file(target, record["suffix"])
            checksum = digest(target)
            if not old or not old.get("sha256") or checksum == old["sha256"]:
                record.update({
                    "status": "already_downloaded", "sha256": checksum,
                    "bytes": target.stat().st_size, "updated_utc": now(),
                    "resolved_url": (old or {}).get("resolved_url", ""),
                    "server_filename": (old or {}).get("server_filename", ""),
                    "content_type": (old or {}).get("content_type", ""),
                })
                return record
        except (OSError, ValueError):
            pass
    part = target.with_name(target.name + ".part")
    errors = []
    for attempt in range(client.args.retries):
        response = None
        try:
            data = dict(record["form"])
            data.update({"DOID": record["document_id"], "SAID": record["country_id"], "CndWAVE": "6"})
            response = client.request(
                "GET" if record["direct"] else "POST", record["download_url"],
                data=None if record["direct"] else data, stream=True,
                headers={"Referer": urljoin(client.base, "AJDocumentationSmpl.jsp")},
            )
            content_type = response.headers.get("Content-Type", "")
            record.update({
                "resolved_url": response.url, "content_type": content_type,
                "server_filename": attachment_filename(response.headers.get("Content-Disposition", "")),
            })
            count = 0
            with part.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=128 * 1024):
                    if chunk:
                        stream.write(chunk)
                        count += len(chunk)
            expected = response.headers.get("Content-Length")
            if expected and expected.isdigit() and not response.headers.get("Content-Encoding"):
                if count != int(expected):
                    raise ValueError(f"Incomplete transfer: expected {expected} bytes, received {count}.")
            validate_file(part, record["suffix"], content_type)
            checksum = digest(part)
            part.replace(target)
            record.update({
                "status": "downloaded", "bytes": count, "sha256": checksum,
                "error": "", "updated_utc": now(),
            })
            return record
        except (requests.RequestException, OSError, ValueError) as exc:
            errors.append(f"Attempt {attempt + 1}: {type(exc).__name__}: {exc}")
            if part.exists():
                part.unlink()
            if attempt + 1 < client.args.retries:
                time.sleep(min(2 ** attempt, 8))
        finally:
            if response is not None:
                response.close()
    record.update({"status": "failed", "error": " | ".join(errors), "updated_utc": now()})
    return record


def process_country(args, root, country, index_form, old_records, discover_only):
    client = Client(args)
    try:
        client.initialize()
        form = dict(index_form)
        form.update({"SAID": country["country_id"], "CndWAVE": "6"})
        html = client.page(urljoin(client.base, "AJDocumentationSmpl.jsp"), form)
        snapshot = within(root, Path("_metadata") / f'country_{country["country_id"]}.html')
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(html, encoding="utf-8")
        records = parse_documents(html, country, client.base)
        for i, record in enumerate(records):
            if record["status"] != "pending" or discover_only:
                continue
            old = old_records.get((record["country_id"], record["document_id"], record["section"]))
            records[i] = download_one(client, root, record, old)
            LOG.info("%s | %s | %s", records[i]["status"], country["country"], record["title"])
        return records, "ok", ""
    except Exception as exc:
        LOG.error("Country failed: %s: %s", country["country"], exc)
        return [], "failed", f"{type(exc).__name__}: {exc}"
    finally:
        client.close()


def make_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--countries", nargs="+", default=COUNTRIES, help="Country names or website IDs.")
    parser.add_argument("--include-integrated", action="store_true", default=INCLUDE_INTEGRATED)
    parser.add_argument("--list-only", action="store_true", default=LIST_ONLY)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--retries", type=int, default=RETRIES)
    parser.add_argument("--connect-timeout", type=float, default=CONNECT_TIMEOUT)
    parser.add_argument("--read-timeout", type=float, default=READ_TIMEOUT)
    parser.add_argument("--pause", type=float, default=PAUSE_SECONDS)
    parser.add_argument("--index-url", default=INDEX_URL)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.retries < 1 or args.pause < 0:
        parser.error("workers/retries must be positive, and pause cannot be negative.")
    if args.connect_timeout <= 0 or args.read_timeout <= 0:
        parser.error("timeouts must be positive.")
    if urlparse(args.index_url).hostname not in {"worldvaluessurvey.org", "www.worldvaluessurvey.org"}:
        parser.error("The index URL must be on the official WVS website.")
    return args


def main(argv=None):
    args = make_args(argv)
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    for handler in [logging.StreamHandler(sys.stdout), logging.FileHandler(root / "download.log", encoding="utf-8")]:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
        LOG.addHandler(handler)
    old_records = {}
    manifest = root / "manifest.json"
    if manifest.exists():
        for row in json.loads(manifest.read_text(encoding="utf-8")):
            old_records[(row["country_id"], row["document_id"], row["section"])] = row
    client = Client(args)
    try:
        client.initialize()
        html = client.page(args.index_url)
        countries, form = parse_countries(html, args.include_integrated)
    finally:
        client.close()
    metadata = root / "_metadata"
    metadata.mkdir(exist_ok=True)
    (metadata / "index.html").write_text(html, encoding="utf-8")
    if args.countries:
        selected = []
        for term in args.countries:
            matches = [c for c in countries if term == c["country_id"] or norm(term) in norm(c["country"])]
            if not matches:
                raise ValueError(f"Country not found in the live index: {term}")
            selected.extend(matches)
        countries = list({c["country_id"]: c for c in selected}.values())
    save_csv(root / "countries.csv", countries, ["country_id", "country"])
    LOG.info("Selected %d country entries. Output: %s", len(countries), root)
    LOG.info("Data Files are excluded by section. Mode: %s", "inventory only" if args.list_only else "download")
    rows = []
    country_status = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {
            pool.submit(process_country, args, root, c, form, old_records, args.list_only): c
            for c in countries
        }
        for future in as_completed(pending):
            country = pending[future]
            records, status, error = future.result()
            rows.extend(records)
            country_status.append({
                **country, "status": status, "documents": sum(r["status"] != "excluded_data_files" for r in records),
                "excluded_data_files": sum(r["status"] == "excluded_data_files" for r in records), "error": error,
            })
            rows.sort(key=lambda r: (r["country"], r["section"], r["document_id"]))
            # Preserve previously inventoried countries when running a subset.
            finished_ids = {c["country_id"] for c in country_status}
            untouched = [r for r in old_records.values() if r["country_id"] not in finished_ids]
            combined = untouched + rows
            save_json(manifest, combined)
            save_csv(root / "manifest.csv", combined, MANIFEST_FIELDS)
            save_csv(root / "country_status.csv", country_status, ["country_id", "country", "status", "documents", "excluded_data_files", "error"])
            LOG.info("Country %d/%d: %s (%s)", len(country_status), len(countries), country["country"], status)
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    errors = sum(c["status"] == "failed" for c in country_status)
    summary = {
        "source": args.index_url, "updated_utc": now(), "list_only": args.list_only,
        "countries_selected": len(countries), "country_page_failures": errors,
        "status_counts": counts, "output": str(root),
    }
    save_json(root / "summary.json", summary)
    LOG.info("Finished: %s; country-page failures: %d", counts, errors)
    LOG.info("Manifest: %s", root / "manifest.csv")
    failed = errors or counts.get("failed", 0) or counts.get("requires_license", 0)
    if failed:
        LOG.warning("Some files were not downloaded. Check manifest.csv and rerun to retry.")
    return 1 if failed else 0


if __name__ == "__main__":
    # Spyder supplies its own kernel arguments, so use the editable settings there.
    in_spyder = "spyder_kernels" in sys.modules
    exit_code = main([] if in_spyder else None)
    if not in_spyder:
        raise SystemExit(exit_code)
