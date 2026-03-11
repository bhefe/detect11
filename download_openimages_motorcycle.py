#!/usr/bin/env python3
import csv, os, argparse, shutil, requests
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

def load_class_map(class_desc_path):
    m = {}
    with open(class_desc_path, newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        for row in r:
            if len(row) >= 2:
                m[row[1].strip().lower()] = row[0].strip()  # name->id
    return m

def collect_imageids_for_label(bbox_csv_paths, label_id):
    ids = set()
    for p in bbox_csv_paths:
        with open(p, newline='', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                if row.get('LabelName') == label_id:
                    ids.add(row.get('ImageID'))
    return ids

def build_imageid_to_url_map(images_tsv_path, imageids_needed):
    mapping = {}
    with open(images_tsv_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if not parts: 
                continue
            # try common layouts: (url, image_id, ...), (url, ...)
            url = parts[0]
            # try to find imageid in other columns
            found = None
            for part in parts[1:]:
                if part in imageids_needed:
                    found = part; break
            # sometimes ImageID is embedded in filename
            if not found:
                stem = Path(url).stem
                if stem in imageids_needed:
                    found = stem
            if found and found not in mapping:
                mapping[found] = url
    return mapping

def download_save(session, url, out_path, timeout=20):
    try:
        r = session.get(url, timeout=timeout, stream=True)
        r.raise_for_status()
        with open(out_path, 'wb') as f:
            for chunk in r.iter_content(1024*16):
                if chunk:
                    f.write(chunk)
        return True, None
    except Exception as e:
        return False, str(e)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--class-descriptions', required=True, help='class-descriptions-boxable.csv')
    p.add_argument('--bbox-csvs', nargs='+', required=True, help='train/val/test bbox CSVs')
    p.add_argument('--images-tsv', required=True, help='TSV mapping URLs to image ids (your open-images .tsv)')
    p.add_argument('--class-name', default='motorcycle', help='class name to filter (case-insensitive, e.g. Motorcycle)')
    p.add_argument('--out', default='openimages_motorcycle', help='output folder')
    p.add_argument('--workers', type=int, default=8, help='download threads')
    p.add_argument('--dry-run', action='store_true', help='only report counts, do not download')
    args = p.parse_args()

    out = Path(args.out)
    imgs_out = out / 'images'; lbls_out = out / 'labels'
    imgs_out.mkdir(parents=True, exist_ok=True); lbls_out.mkdir(parents=True, exist_ok=True)

    class_map = load_class_map(Path(args.class_descriptions))
    label_id = class_map.get(args.class_name.lower())
    if not label_id:
        print('Class name not found in class-descriptions. Provide exact display name. Examples:', list(class_map.keys())[:10])
        return

    print('Collecting ImageIDs for label', args.class_name, '->', label_id)
    imageids = collect_imageids_for_label(args.bbox_csvs, label_id)
    print('Found ImageIDs with boxes:', len(imageids))
    if not imageids:
        return

    print('Building imageID -> URL map from', args.images_tsv)
    id2url = build_imageid_to_url_map(args.images_tsv, imageids)
    found = len(id2url)
    print(f'Matched URLs for {found} / {len(imageids)} imageIDs')

    if args.dry_run:
        # report a few missing examples
        missing = list(imageids - set(id2url.keys()))[:20]
        if missing:
            print('Missing ImageIDs (no URL in TSV):', missing)
        return

    session = requests.Session()
    to_download = []
    # read bbox rows again to gather boxes per image (normalized already)
    boxes_by_image = defaultdict(list)
    for pth in args.bbox_csvs:
        with open(pth, newline='', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                iid = row.get('ImageID')
                if iid in id2url and row.get('LabelName') == label_id:
                    xmin,xmax = float(row['XMin']), float(row['XMax'])
                    ymin,ymax = float(row['YMin']), float(row['YMax'])
                    xc = (xmin + xmax)/2.0; yc = (ymin + ymax)/2.0
                    w = xmax - xmin; h = ymax - ymin
                    boxes_by_image[iid].append((0, xc, yc, w, h))  # class 0

    for iid, url in id2url.items():
        # derive extension from url
        ext = Path(url).suffix.split('?')[0] or '.jpg'
        fname = f"{iid}{ext}"
        to_download.append((iid, url, imgs_out / fname))

    print('Starting downloads:', len(to_download))
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {}
        for iid, url, outpath in to_download:
            futures[ex.submit(download_save, session, url, outpath)] = (iid, url, outpath)
        for fut in as_completed(futures):
            iid, url, outpath = futures[fut]
            ok, err = fut.result()
            if not ok:
                print('FAILED', iid, url, err)

    # write labels
    written = 0
    for iid, boxes in boxes_by_image.items():
        # find actual saved image filename (may be .jpg/.jpeg/.png)
        candidates = list(imgs_out.glob(f"{iid}.*"))
        if not candidates:
            continue
        imgname = candidates[0].name
        labelf = lbls_out / (Path(imgname).stem + '.txt')
        with open(labelf, 'w', encoding='utf-8') as f:
            for (cls, xc, yc, w, h) in boxes:
                f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
        written += 1

    print('Done. images saved:', len(list(imgs_out.iterdir())), 'labels written:', written)

if __name__ == '__main__':
    main()