import argparse
import json
from pathlib import Path

def try_decodings(data):
    encs = ['utf-8', 'utf-8-sig', 'utf-16', 'utf-16-le', 'utf-16-be', 'latin-1']
    for e in encs:
        try:
            return data.decode(e), e
        except Exception:
            continue
    return None, None


def extract_paths_from_json(text):
    try:
        obj = json.loads(text)
    except Exception:
        return None
    paths = []
    if isinstance(obj, list):
        # list of objects or strings
        for item in obj:
            if isinstance(item, str):
                paths.append(item)
            elif isinstance(item, dict) and 'file' in item:
                paths.append(item['file'])
    elif isinstance(obj, dict):
        # dict with file keys? try to find values
        if 'file' in obj and isinstance(obj['file'], str):
            paths.append(obj['file'])
        else:
            # try to walk and collect all string values that look like paths
            def walk(o):
                if isinstance(o, str):
                    paths.append(o)
                elif isinstance(o, dict):
                    for v in o.values():
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
            walk(obj)
    return paths


def sanitize_path(p: str) -> str:
    if not p:
        return ''
    # remove embedded null chars
    p = p.replace('\x00', '')
    p = p.replace('\u0000', '')
    # Some entries may have literal '\\' escapes; keep as-is
    return p.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', '-i', default='changed_files.txt')
    p.add_argument('--output', '-o', default='changed_files_utf8.txt')
    p.add_argument('--report', '-r', default='sanitized_files_report.json')
    args = p.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        print('Input file not found:', inp)
        return

    data = inp.read_bytes()
    text, enc = try_decodings(data)
    if text is None:
        print('Failed to decode file with common encodings, falling back to latin-1')
        text = data.decode('latin-1', errors='ignore')
        enc = 'latin-1'

    paths = []
    # If looks like JSON, attempt extraction
    stripped = text.lstrip()
    if stripped.startswith('[') or stripped.startswith('{'):
        jpaths = extract_paths_from_json(text)
        if jpaths:
            paths = jpaths
        else:
            # fallback to lines
            paths = text.splitlines()
    else:
        paths = text.splitlines()

    cleaned = []
    seen = set()
    for line in paths:
        s = sanitize_path(line)
        if not s:
            continue
        # On Windows, paths may be quoted; strip quotes
        if s.startswith('"') and s.endswith('"'):
            s = s[1:-1]
        if s in seen:
            continue
        seen.add(s)
        cleaned.append(s)

    outp = Path(args.output)
    outp.write_text('\n'.join(cleaned), encoding='utf-8')

    report = {
        'input': str(inp),
        'input_encoding_detected': enc,
        'output': str(outp),
        'total_input_lines': len(paths),
        'total_cleaned_paths': len(cleaned)
    }
    Path(args.report).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Wrote', report['total_cleaned_paths'], 'paths to', outp)
    print('Report saved to', args.report)

if __name__ == '__main__':
    main()
