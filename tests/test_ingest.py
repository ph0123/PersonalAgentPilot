from papilot.collect import filename_for, slugify, unique_filenames
from papilot.ingest import _html_to_text, _load_text, build_chunks, clean, is_table_of_contents

RFC = (
    "\n\n\nRosenberg, et. al.          Standards Track                     [Page 1]\n"
    "\f\n"
    "RFC 3261            SIP: Session Initiation Protocol           June 2002\n\n\n"
    "   The Via header field indicates the transport used for the transaction\n"
    "   and identifies the location where the response is to be sent.\n\n\n"
    "Rosenberg, et. al.          Standards Track                     [Page 2]\n"
)


def test_rfc_pages_are_split_and_chrome_is_stripped():
    pages = _load_text(RFC)
    assert [p.number for p in pages] == [1, 2]
    body = pages[1].text
    assert "Via header field" in body
    assert "[Page 2]" not in body
    assert "June 2002" not in body


def test_plain_text_without_form_feeds_is_one_unpaged_document():
    pages = _load_text("just some notes\nsecond line")
    assert len(pages) == 1 and pages[0].number == 0


def test_table_of_contents_page_is_detected():
    toc = "\n".join(f"   {i}.{i} Some Section Title ........... {i * 3}" for i in range(1, 12))
    assert is_table_of_contents(toc)
    assert not is_table_of_contents("Real prose.\n" * 10)


def test_clean_collapses_whitespace_and_drops_toc_lines():
    text = "   Hello    world  \n\n\n\n\n8.1 Overview ........ 12\nNext"
    assert clean(text) == "Hello world\n\nNext"


def test_html_keeps_main_content_and_drops_navigation():
    html = (
        "<html><body><nav>Menu Home</nav><main><h1>Deadlines</h1>"
        "<p>A deadline says how long a client waits.</p></main>"
        "<script>track()</script><footer>Copyright</footer></body></html>"
    )
    text = _html_to_text(html)
    assert "how long a client waits" in text
    assert "Menu" not in text and "track()" not in text and "Copyright" not in text


def test_word_documents_are_read_with_headings_and_tables(tmp_path):
    import docx

    from papilot.ingest import load_file

    document = docx.Document()
    document.add_heading("Leave policy", level=1)
    document.add_paragraph("Employees receive 25 days of paid leave per year.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Role", "Notice period"
    table.cell(1, 0).text, table.cell(1, 1).text = "Engineer", "3 months"
    path = tmp_path / "handbook.docx"
    document.save(str(path))

    (page,) = load_file(path)
    assert page.number == 0
    assert "Leave policy" in page.text and "25 days of paid leave" in page.text
    assert "Engineer | 3 months" in page.text


def test_pdf_pages_keep_their_numbers(tmp_path):
    import pymupdf

    from papilot.ingest import load_file

    path = tmp_path / "manual.pdf"
    with pymupdf.open() as pdf:
        for text in ("First page about pumps.", "Second page about valves."):
            pdf.new_page().insert_text((72, 72), text)
        pdf.save(path)

    pages = load_file(path)
    assert [p.number for p in pages] == [1, 2]
    assert "valves" in pages[1].text


def test_filenames_are_short_and_stable():
    assert filename_for("https://www.rfc-editor.org/rfc/rfc3261.txt", ".txt") == "rfc3261.txt"
    assert filename_for("https://grpc.io/docs/guides/auth/", ".html") == "guides_auth.html"
    assert filename_for("https://example.org/", ".html") == "example.org.html"
    assert slugify("Session Initiation Protocol") == "session_initiation_protocol"


def test_build_chunks_carries_provenance_and_deduplicates(sandbox):
    raw = sandbox / "raw"
    (raw / "a").mkdir(parents=True)
    (raw / "b").mkdir()
    paragraph = "The Via header field records the path taken by the request so far. " * 4
    (raw / "a" / "intro.txt").write_text(paragraph, encoding="utf-8")
    (raw / "b" / "intro.txt").write_text(paragraph, encoding="utf-8")  # exact duplicate
    (raw / "a" / "other.txt").write_text("RTCP carries reception statistics. " * 6, "utf-8")

    provenance = {"a/intro.txt": {"url": "https://x/intro", "license": "MIT", "origin": "download"}}
    rows = build_chunks(raw, "demo", "docs_demo", provenance)

    assert len(rows) == 2  # the duplicate was dropped
    first = next(r for r in rows if "Via" in r["text"])
    assert first["metadata"] == {
        "domain": "demo",
        "source": "a/intro.txt",
        "page": 0,
        "url": "https://x/intro",
        "license": "MIT",
        "origin": "download",
    }
    assert first["id"].startswith("docs_demo:")


def test_urls_that_would_share_a_file_name_are_told_apart():
    urls = [
        "https://docs.pjsip.org/en/latest/overview/intro.html",
        "https://docs.pjsip.org/en/latest/pjsua2/intro.html",
        "https://docs.pjsip.org/en/latest/overview/features.html",
    ]
    names = unique_filenames(urls, ".html")
    assert names == {
        urls[0]: "overview_intro.html",
        urls[1]: "pjsua2_intro.html",
        urls[2]: "features.html",  # unaffected names stay short
    }


def test_optional_wikipedia_sources_are_skipped_not_failed(sandbox, monkeypatch, capsys):
    """A fresh install has no COLLECT_CONTACT: the Wikipedia articles are skipped on purpose
    and must not be reported as failures (a new user would think something is broken)."""
    from papilot import collect

    pack = sandbox / "data" / "domains" / "wikionly"
    pack.mkdir(parents=True)
    (pack / "sources.yaml").write_text(
        "name: wikionly\nsources:\n  - name: wiki\n    type: wiki_api\n    titles: [A, B, C]\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("COLLECT_CONTACT", raising=False)
    collect.get_settings.cache_clear()
    manifest = collect.collect("wikionly")
    out = capsys.readouterr().out
    assert manifest["failures"] == [] and len(manifest["skipped"]) == 3
    assert "FAILED" not in out
    assert "3 optional skipped, nothing failed" in out


def test_a_short_document_is_kept_whole_but_short_fragments_of_long_ones_are_not(tmp_path, sandbox):
    """Found by testing the README: a one-sentence note was dropped as 'too short'."""
    from papilot.ingest import build_chunks

    (tmp_path / "note.txt").write_text(
        "Pump manual.\n\nThe Borealis-9 pump must be serviced every 750 operating hours.\n",
        encoding="utf-8",
    )
    (tmp_path / "empty.txt").write_text("  \n ", encoding="utf-8")
    rows = build_chunks(tmp_path, "d", "docs_d", {})
    texts = [r["text"] for r in rows]
    assert any("750 operating hours" in t for t in texts)
    assert not any(r["metadata"]["source"] == "empty.txt" for r in rows)
