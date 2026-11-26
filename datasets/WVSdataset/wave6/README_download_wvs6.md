# WVS Wave 6 country-document downloader

`download_wvs6_documents.py` reads the live country list at:

https://worldvaluessurvey.org/AJDocumentation.jsp?CndWAVE=6

It downloads every attachment outside the **Data Files** section of each country
page. This includes questionnaire translations, interview cards, sampling and
methodology documents, codebooks, results, and attachments in other labelled
sections. It does not restrict downloads to PDF files. It does not download or
unpack the survey microdata, submit registration details, or accept licences.

## Installation

Run this in the Python environment used by Spyder or your terminal:

```text
python -m pip install requests beautifulsoup4
```

No pandas, NumPy, browser driver, or PDF package is required.

## Spyder

Open `download_wvs6_documents.py`, edit the **USER SETTINGS** block at the top,
and run the file. With the default settings, all countries are processed and
documents are saved in the `documentation` folder beside the script.

```python
OUTPUT_DIR = Path(__file__).resolve().parent / "documentation"
COUNTRIES = []
LIST_ONLY = False
WORKERS = 3
RETRIES = 3
```

Set `COUNTRIES = ["China", "United States"]` to limit countries, or set
`LIST_ONLY = True` to inventory links without downloading attachments.

The **Integrated documentation** entry is separate from the country list. Set
`INCLUDE_INTEGRATED = True` to process it as well; Data Files are still excluded.

## Terminal

```text
python download_wvs6_documents.py
python download_wvs6_documents.py --list-only
python download_wvs6_documents.py --countries China "United States"
python download_wvs6_documents.py --include-integrated
python download_wvs6_documents.py --output "D:\WVS6_documents"
```

## Outputs and restarts

Documents are grouped by country and website section. Document IDs are retained
in filenames to avoid collisions. Files are not unpacked or executed.

- `manifest.csv`: document titles, source URLs, paths, status, byte counts, SHA-256
  checksums, and errors. The CSV uses UTF-8 with BOM for Windows Excel.
- `manifest.json`: the same inventory with the public form metadata used for
  requests. Browser-session cookies are never saved in the inventory.
- `countries.csv`: countries selected in the current run.
- `country_status.csv`: country-page errors and counts, including excluded data
  attachments.
- `summary.json`: totals for the current run.
- `download.log`: progress and errors.
- `_metadata`: snapshots of the index and country pages for auditing.

Re-running checks completed files and skips valid downloads whose saved checksums
match. Failed attachments are requested again. An interrupted attachment restarts
from its beginning; this script does not promise HTTP byte-range resumption.
Temporary transfers use `.part` files and become final files only after validation.

`excluded_data_files` entries are inventory records only: no download request is
sent for them. A non-data document requiring a licence is recorded as
`requires_license`, without accepting the licence automatically.

## Empty responses from the WVS server

The downloader initializes a normal public WVS visitor session, retains its
cookies in memory, and submits the document form used by the website. Some server
responses may have HTTP status 200 but contain only whitespace or an HTML error
page. These are treated as failures, not as downloaded PDFs. They are recorded in
`manifest.csv`, and the terminal run exits with status 1 if files or country pages
failed. A successful HTTP status alone is not evidence of a successful download.

If this happens repeatedly, inspect the corresponding download on the website
and retry later. Existing successful downloads are preserved. The script keeps
HTTPS certificate verification enabled and does not substitute files from other
archives without telling you.
