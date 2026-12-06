"""Build the venue adaptations without changing the author-confirmed long paper.

Run in the remote wty_LTL environment from the repository root.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LONG = ROOT / 'overleaf/HiLTL-final'
OUT = ROOT / 'results/submission/venue-versions-20261030'
WORK = ROOT / 'experiments/venue-versions-20261030'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_rows(text, label):
    """Read the simple, hand-written numeric tables in the long/adapted papers."""
    at = text.index('\\label{' + label + '}')
    start = text.rfind('\\begin{table', 0, at)
    end = text.index('\\end{table', at)
    block = text[start:end]
    tabular = block[block.index('\\begin{tabular}'):block.index('\\end{tabular}')]
    rows = {}
    for row in tabular.split('\\\\'):
        if '&' not in row:
            continue
        cells = [x.strip() for x in row.split('&')]
        # Strip the tabular header and booktabs commands preceding the first cell.
        key = cells[0].splitlines()[-1]
        key = re.sub(r'\\(?:toprule|midrule|bottomrule)', '', key).strip()
        key = key.replace('(internal)', '').replace('\\_', '_').strip()
        rows[key] = cells[1:]
    return rows


def numeric(cells):
    return re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?', ' '.join(cells))


def check_content(source, venue):
    """Verify unchanged numerical rows, configuration flags, bib entries and assets."""
    original = (LONG / 'LTL/manuscript.tex').read_text(encoding='utf-8')
    adapted = (source / 'manuscript.tex').read_text(encoding='utf-8')
    checks = []
    pairs = [
        ('tab:overall_performance', 'tab:aggregate'),
        ('tab:cross_env', 'tab:cross'),
        ('tab:hv-steps-rewards', 'tab:steps'),
        ('tab:ablation', 'tab:ablation'),
    ]
    keys = {
        'tab:overall_performance': ['LTL2Action', 'GCRL-LTL', 'baseline', 'hv_only', 'msgnn_only', 'hv_track', 'msgnn_track', 'full_no_options', 'full_all'],
        'tab:cross_env': ['LTL2Action', 'GCRL-LTL', 'baseline', 'hv_only', 'hv_track'],
        'tab:hv-steps-rewards': ['baseline', 'hv_only', 'hv_track'],
        'tab:ablation': ['Complete (hv_track)', '- HV network', '- Automaton Tracking', '- Dynamic fusion ($\\beta(q)$)'],
    }
    for old_label, new_label in pairs:
        old_rows, new_rows = table_rows(original, old_label), table_rows(adapted, new_label)
        for key in keys[old_label]:
            new_key = key
            if old_label == 'tab:ablation':
                new_key = {'- HV network': 'HV network', '- Automaton Tracking': 'Automaton tracking',
                           '- Dynamic fusion ($\\beta(q)$)': 'Dynamic fusion'}.get(key, key)
            old_cells, new_cells = old_rows[key], new_rows[new_key]
            if old_label == 'tab:overall_performance':
                new_cells = new_cells[1:]
            if old_label == 'tab:hv-steps-rewards':
                old_cells = [old_cells[i] for i in [0, 1, 2, 4]]
            assert numeric(old_cells) == numeric(new_cells), (venue, new_label, key, old_cells, new_cells)
            checks.append(dict(long_table=old_label, adapted_table=new_label, row=key, values=numeric(new_cells)))
    original_configs = table_rows(original, 'tab:configurations')
    adapted_configs = table_rows(adapted, 'tab:aggregate')
    for key in keys['tab:overall_performance'][2:]:
        expected = [int('\\checkmark' in x) for x in original_configs[key]]
        actual = [int(x) for x in adapted_configs[key][0].split('/')]
        assert expected == actual, (venue, key, expected, actual)
    old_entries = {m.group(1): m.group(0) for m in re.finditer(
        r'(?ms)^@\w+\{([^,]+),.*?^\}', (LONG / 'LTL/ref.bib').read_text())}
    entries = {m.group(1): m.group(0) for m in re.finditer(
        r'(?ms)^@\w+\{([^,]+),.*?^\}', (source / 'ref.bib').read_text())}
    omitted_urls = []
    for key, entry in entries.items():
        expected = old_entries[key]
        if venue == 'PAKDD' and key != 'deepltl' and re.search(
                r'^\s*(?:booktitle|journal|publisher)\s*=', expected, re.M):
            expected = re.sub(r'^\s*url\s*=.*\n', '', expected, flags=re.M)
            if expected != old_entries[key]:
                omitted_urls.append(key)
        assert expected == entry, (venue, 'Bibliographic publication metadata changed', key)
    images = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', adapted)
    for name in images:
        assert digest(source / 'figures' / name) == digest(LONG / 'LTL' / name)
    performance_source = (source / 'performance.tex').read_text()
    plotted_gains = [(int(index), float(gain)) for index, gain in re.findall(
        r'(\d)/([-+]?\d+(?:\.\d+)?)/[a-z]+/', performance_source)]
    assert plotted_gains == list(enumerate([0, 4.5, 2.3, 6.4, 3.1, -0.4, 3.2]))
    return dict(numeric_rows_verified=checks, configuration_rows_verified=7,
                bibliography_entries_verified=len(entries),
                omitted_optional_bibliography_urls=omitted_urls, unchanged_images=images,
                aggregate_plot_values_verified=plotted_gains)


def fetch_requirements():
    import concurrent.futures
    import requests
    from bs4 import BeautifulSoup

    urls = {
        'isj-authors': 'https://ieeesystemscouncil.org/publication/ieee-systems-journal/instructions-for-authors',
        'isj-scope': 'https://ieeesystemscouncil.org/publication/ieee-systems-journal',
        'pakdd-authors': 'https://pakdd2027.org/pages/calls/authors-kit',
        'pakdd-research': 'https://pakdd2027.org/pages/calls/research',
        'pakdd-dates': 'https://pakdd2027.org/pages/dates',
        'springer-lncs': 'https://link.springer.com/series/558/information-for-authors-and-editors',
        'springer-instructions-pdf': 'https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/27852130/data/Instructions for Authors PDF',
    }

    def fetch(item):
        key, url = item
        row = dict(key=key, url=url)
        try:
            response = requests.get(url, timeout=(10, 35))
            row.update(status=response.status_code, final_url=response.url,
                       sha256=hashlib.sha256(response.content).hexdigest())
            if response.content.startswith(b'%PDF'):
                import fitz
                document = fitz.open(stream=response.content, filetype='pdf')
                row.update(text='\n'.join(page.get_text() for page in document), links=[])
                return row
            soup = BeautifulSoup(response.content, 'html.parser')
            row['links'] = [dict(text=a.get_text(' ', strip=True), href=a['href'])
                            for a in soup.find_all('a', href=True)
                            if re.search('template|latex|guideline|licen|zip', a.text + a['href'], re.I)]
            for tag in soup(['script', 'style', 'header', 'footer', 'nav']):
                tag.decompose()
            row['text'] = soup.get_text('\n', strip=True)
        except Exception as exc:
            row['error'] = str(exc)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(fetch, urls.items()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'official-requirements.json').write_text(
        json.dumps(dict(checked='2026-10-30', sources=rows), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for row in rows:
        print(json.dumps({key: value for key, value in row.items() if key != 'text'}, ensure_ascii=False), flush=True)


def build(venue):
    import fitz

    source = ROOT / 'overleaf' / ('HiLTL-' + venue)
    content = check_content(source, venue)
    work = WORK / venue
    work.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix in {'.tex', '.bib', '.cls', '.bst', '.sty'}:
            shutil.copy2(path, work / path.name)
    assets = work / 'figures'
    assets.mkdir(exist_ok=True)
    if (source / 'figures').exists():
        for path in (source / 'figures').iterdir():
            shutil.copy2(path, assets / path.name)
    commands = [
        ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'manuscript.tex'],
        ['bibtex', 'manuscript'],
        ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'manuscript.tex'],
        ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'manuscript.tex'],
    ]
    runs = []
    for index, command in enumerate(commands, 1):
        result = subprocess.run(command, cwd=work, capture_output=True, text=True)
        (work / f'build-{index}.log').write_text(result.stdout + result.stderr, encoding='utf-8')
        runs.append(dict(command=command, returncode=result.returncode))
        if result.returncode:
            raise RuntimeError(f'{venue}: build failed; see {work}/build-{index}.log')
    text = (source / 'manuscript.tex').read_text(encoding='utf-8')
    log = (work / 'manuscript.log').read_text(errors='replace')
    citations = {key.strip() for match in re.findall(r'\\cite\w*\{([^}]+)\}', text)
                 for key in match.split(',')}
    bib = set(re.findall(r'@\w+\{([^,]+),', (source / 'ref.bib').read_text()))
    labels = re.findall(r'\\label\{([^}]+)\}', text)
    refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', text)
    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', text, re.S).group(1)
    abstract = abstract.split('\\keywords')[0]
    pdf = fitz.open(work / 'manuscript.pdf')
    report = dict(venue=venue, environment=os.environ.get('CONDA_DEFAULT_ENV'),
                  source_sha256=digest(source / 'manuscript.tex'), bib_sha256=digest(source / 'ref.bib'),
                  tex_files_sha256={p.name: digest(p) for p in source.glob('*.tex')},
                  runs=runs, pages=len(pdf), page_limit=8 if venue == 'ISJ' else 12,
                  page_sizes_pt=[[round(p.rect.width, 2), round(p.rect.height, 2)] for p in pdf],
                  abstract_words=len(abstract.split()), citation_count=len(citations),
                  missing_citations=sorted(citations - bib), unused_bib=sorted(bib - citations),
                  undefined_refs=sorted(set(refs) - set(labels)),
                  duplicate_labels=sorted({x for x in labels if labels.count(x) > 1}),
                  overfull=re.findall(r'Overfull[^\n]+', log),
                  warnings=re.findall(r'(?:LaTeX|Package \w+) Warning[^\n]+', log),
                  pdftex_warnings=re.findall(r'pdfTeX warning[^\n]+', log),
                  content_consistency=content,
                  pdf_metadata=pdf.metadata,
                  all_fonts_embedded=all(pdf.extract_font(font[0])[3] for page in pdf for font in page.get_fonts()),
                  type3_fonts=sorted({font[3] for page in pdf for font in page.get_fonts() if font[2] == 'Type3'}),
                  template_files={p.name: digest(p) for p in source.iterdir() if p.suffix in {'.cls', '.bst'}})
    (work / 'extracted.txt').write_text('\n'.join(page.get_text() for page in pdf), encoding='utf-8')
    assert report['pages'] <= report['page_limit'], (venue, 'Page limit exceeded')
    assert not any(report[key] for key in ['missing_citations', 'unused_bib', 'undefined_refs', 'duplicate_labels', 'overfull'])
    assert report['all_fonts_embedded']
    assert not report['type3_fonts']
    assert 150 <= report['abstract_words'] <= 200
    if venue == 'PAKDD':
        # The public repository is named; review exports must not carry its identity.
        pdf_text = '\n'.join(page.get_text() for page in pdf)
        for identity in ['tianyvc', '1038095778', 'FolkLorEra', 'chenyuetan', 'github.com/tianyvc', '/home/dell']:
            assert identity.lower() not in (pdf_text + str(pdf.metadata)).lower()
    shutil.copy2(work / 'manuscript.pdf', source / 'manuscript.pdf')
    export = WORK / 'exports' / ('HiLTL-' + venue + '-source.zip')
    export.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(export, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.rglob('*')):
            if path.is_file() and path.suffix in {'.tex', '.bib', '.cls', '.bst', '.sty', '.png', '.pdf'}:
                archive.write(path, path.relative_to(source).as_posix())
    report['source_archive'] = dict(path=export.relative_to(ROOT).as_posix(), sha256=digest(export))
    report['pdf_sha256'] = digest(source / 'manuscript.pdf')
    return report


def verify_exports(venues):
    """Compile the exported ZIPs in fresh directories with no long-paper fallback."""
    import fitz

    results = []
    parent = WORK
    for venue in venues:
        previous = json.loads((OUT / (venue.lower() + '-build.json')).read_text())
        exported = ROOT / previous['source_archive']['path']
        assert digest(exported) == previous['source_archive']['sha256']
        with tempfile.TemporaryDirectory(prefix='standalone-' + venue + '-', dir=parent) as temporary:
            work = Path(temporary)
            with zipfile.ZipFile(exported) as archive:
                for member in archive.namelist():
                    assert not Path(member).is_absolute() and '..' not in Path(member).parts
                archive.extractall(work)
            commands = [
                ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'manuscript.tex'],
                ['bibtex', 'manuscript'],
                ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'manuscript.tex'],
                ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'manuscript.tex'],
            ]
            for command in commands:
                process = subprocess.run(command, cwd=work, capture_output=True, text=True)
                if process.returncode:
                    raise RuntimeError(f'{venue} standalone build failed: ' + process.stdout[-3000:])
            pdf = fitz.open(work / 'manuscript.pdf')
            reference = fitz.open(ROOT / 'overleaf' / ('HiLTL-' + venue) / 'manuscript.pdf')
            assert len(pdf) == len(reference) == previous['pages']
            assert '\n'.join(page.get_text() for page in pdf) == '\n'.join(page.get_text() for page in reference)
            results.append(dict(venue=venue, standalone_build='passed', pages=len(pdf),
                                extracted_text_matches_delivered_pdf=True,
                                source_archive_sha256=digest(exported)))
    (OUT / 'standalone-exports.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False, indent=2))


def review_layout(venues):
    """Export every PDF page for visual review and record where captions occur."""
    import fitz
    from PIL import Image, ImageDraw
    preview = WORK / 'previews'
    preview.mkdir(parents=True, exist_ok=True)
    reports = []
    for venue in venues:
        document = fitz.open(ROOT / f'overleaf/HiLTL-{venue}/manuscript.pdf')
        pages, thumbnails = [], []
        for index, page in enumerate(document, 1):
            # Use Poppler for visual QA when it is available; extraction remains MuPDF.
            if not shutil.which('pdftoppm'):
                page.get_pixmap(matrix=fitz.Matrix(1.25, 1.25)).save(
                    preview / f'{venue}-page-{index}.png')
            pix = page.get_pixmap(matrix=fitz.Matrix(.65, .65))
            im = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
            canvas = Image.new('RGB', (pix.width, pix.height + 24), '#dddddd')
            canvas.paste(im, (0, 24))
            ImageDraw.Draw(canvas).text((10, 5), f'{venue} page {index}', fill='black')
            thumbnails.append(canvas)
            plain = page.get_text()
            spans = [span for block in page.get_text('dict')['blocks'] if 'lines' in block
                     for line in block['lines'] for span in line['spans'] if span['text'].strip()]
            pages.append(dict(page=index, words=len(plain.split()),
                              raster_images=len(page.get_images()),
                              raster_placement_dpi=[dict(pixels=[info['width'], info['height']],
                                  x_dpi=round(72 * info['width'] / (info['bbox'][2] - info['bbox'][0]), 1),
                                  y_dpi=round(72 * info['height'] / (info['bbox'][3] - info['bbox'][1]), 1))
                                  for info in page.get_image_info()],
                              caption_markers=re.findall(r'(?m)^(?:Fig\. \d+\.|Table \d+\.|TABLE [IVX]+$)', plain),
                              smallest_text_pt=round(min(s['size'] for s in spans), 2)))
        width, height = thumbnails[0].size
        sheet = Image.new('RGB', (width * 3, height * ((len(thumbnails) + 2) // 3)), '#aaaaaa')
        for index, im in enumerate(thumbnails):
            sheet.paste(im, ((index % 3) * width, (index // 3) * height))
        sheet.save(preview / f'{venue}-contact.png')
        if shutil.which('pdftoppm'):
            subprocess.run(['pdftoppm', '-r', '110', '-png',
                            str(ROOT / f'overleaf/HiLTL-{venue}/manuscript.pdf'),
                            str(preview / f'{venue}-poppler')], check=True, capture_output=True)
        reports.append(dict(venue=venue, pdf_sha256=digest(ROOT / f'overleaf/HiLTL-{venue}/manuscript.pdf'),
                            rendering_engine='Poppler' if shutil.which('pdftoppm') else 'MuPDF',
                            pages=pages))
    (OUT / 'layout-review.json').write_text(json.dumps(reports, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(reports, indent=2))


def main():
    global OUT, WORK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch-requirements', action='store_true')
    parser.add_argument('--check-exports', action='store_true')
    parser.add_argument('--review-layout', action='store_true')
    parser.add_argument('--venue', choices=['ISJ', 'PAKDD', 'all'], default='all')
    parser.add_argument('--report-dir', type=Path, default=OUT,
                        help='Evidence directory; use a dated directory for a new revision.')
    parser.add_argument('--work-dir', type=Path, default=WORK,
                        help='Build, preview, and ZIP directory (normally under experiments).')
    args = parser.parse_args()
    if os.environ.get('CONDA_DEFAULT_ENV') != 'wty_LTL':
        raise RuntimeError('Run only in the remote conda environment wty_LTL')
    OUT = (ROOT / args.report_dir).resolve()
    WORK = (ROOT / args.work_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    venues = ['ISJ', 'PAKDD'] if args.venue == 'all' else [args.venue]
    if args.fetch_requirements:
        fetch_requirements()
        return
    if args.check_exports:
        verify_exports(venues)
        return
    if args.review_layout:
        review_layout(venues)
        return
    before = {str(p.relative_to(ROOT)): digest(p) for p in LONG.rglob('*') if p.is_file()}
    reports = [build(v) for v in venues]
    assert before == {str(p.relative_to(ROOT)): digest(p) for p in LONG.rglob('*') if p.is_file()}
    OUT.mkdir(parents=True, exist_ok=True)
    for report in reports:
        (OUT / (report['venue'].lower() + '-build.json')).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({key: report[key] for key in [
            'venue', 'pages', 'page_limit', 'abstract_words', 'citation_count',
            'missing_citations', 'undefined_refs', 'overfull', 'warnings',
            'all_fonts_embedded', 'type3_fonts', 'source_archive',
        ]}, ensure_ascii=False, indent=2), flush=True)
    (OUT / 'long-paper-manifest.json').write_text(json.dumps(before, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
