"""Convert DOTA-style quadrilateral annotations to COCO horizontal boxes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image


DATASET_CLASSES = {
    'dior': (
        'airplane', 'airport', 'ground track field', 'harbor',
        'baseball field', 'overpass', 'basketball court', 'ship', 'bridge',
        'stadium', 'storage tank', 'tennis court', 'expressway service area',
        'train station', 'expressway toll station', 'vehicle', 'golf field',
        'windmill', 'chimney', 'dam',
    ),
    'dota-v1': (
        'plane', 'ship', 'storage tank', 'baseball diamond', 'tennis court',
        'basketball court', 'ground track field', 'harbor', 'bridge',
        'large vehicle', 'small vehicle', 'helicopter', 'roundabout',
        'soccer ball field', 'swimming pool',
    ),
    'dota-v1.5': (
        'plane', 'ship', 'storage tank', 'baseball diamond', 'tennis court',
        'basketball court', 'ground track field', 'harbor', 'bridge',
        'large vehicle', 'small vehicle', 'helicopter', 'roundabout',
        'soccer ball field', 'swimming pool', 'container crane',
    ),
    'dota-v2': (
        'plane', 'ship', 'storage tank', 'baseball diamond', 'tennis court',
        'basketball court', 'ground track field', 'harbor', 'bridge',
        'large vehicle', 'small vehicle', 'helicopter', 'roundabout',
        'soccer ball field', 'swimming pool', 'container crane', 'airport',
        'helipad',
    ),
}

DIOR_ALIASES = {
    'groundtrackfield': 'ground track field',
    'baseballfield': 'baseball field',
    'basketballcourt': 'basketball court',
    'storagetank': 'storage tank',
    'tenniscourt': 'tennis court',
    'trainstation': 'train station',
    'golffield': 'golf field',
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--annotations', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument(
        '--dataset', choices=DATASET_CLASSES, required=True,
        help='Built-in class vocabulary and aliases to use.')
    parser.add_argument(
        '--image-ext', default='.jpg',
        help='Only convert this image extension, for example .jpg or .png.')
    parser.add_argument(
        '--skip-unknown', action='store_true',
        help='Skip unknown annotation labels instead of failing.')
    return parser.parse_args()


def normalize_label(label, dataset):
    normalized = ' '.join(
        label.strip().lower().replace('_', ' ').replace('-', ' ').split())
    if dataset == 'dior':
        return DIOR_ALIASES.get(normalized.replace(' ', ''), normalized)
    return normalized


def parse_annotation(path, width, height, dataset, category_ids,
                     skip_unknown):
    annotations = []
    unknown = Counter()
    if not path.exists():
        return annotations, unknown

    for line_number, line in enumerate(
            path.read_text(encoding='utf-8-sig').splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) < 9:
            raise ValueError(
                f'{path}:{line_number}: expected at least 9 fields')

        coordinates = [float(value) for value in fields[:8]]
        label = normalize_label(' '.join(fields[8:-1]), dataset)
        if label not in category_ids:
            unknown[label] += 1
            if skip_unknown:
                continue
            raise ValueError(
                f'{path}:{line_number}: unknown label {label!r}')

        xs = coordinates[0::2]
        ys = coordinates[1::2]
        x1 = max(0.0, min(xs))
        y1 = max(0.0, min(ys))
        x2 = min(float(width), max(xs))
        y2 = min(float(height), max(ys))
        box_width = x2 - x1
        box_height = y2 - y1
        if box_width < 1 or box_height < 1:
            continue

        annotations.append({
            'category_id': category_ids[label],
            'bbox': [x1, y1, box_width, box_height],
            'area': box_width * box_height,
            'segmentation': [coordinates],
            'iscrowd': 0,
            'difficult': int(fields[-1]),
        })
    return annotations, unknown


def main():
    args = parse_args()
    extension = args.image_ext.lower()
    if not extension.startswith('.'):
        extension = f'.{extension}'

    classes = DATASET_CLASSES[args.dataset]
    category_ids = {name: index for index, name in enumerate(classes, start=1)}
    coco = {
        'images': [],
        'annotations': [],
        'categories': [
            {'id': category_id, 'name': name}
            for name, category_id in category_ids.items()
        ],
    }
    category_counts = Counter()
    unknown_counts = Counter()
    annotation_id = 1

    image_paths = sorted(
        path for path in args.images.iterdir()
        if path.is_file() and path.suffix.lower() == extension)
    if not image_paths:
        raise FileNotFoundError(
            f'No {extension} images found in {args.images}')

    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            width, height = image.size
        coco['images'].append({
            'id': image_id,
            'file_name': image_path.name,
            'width': width,
            'height': height,
        })

        annotation_path = args.annotations / f'{image_path.stem}.txt'
        objects, unknown = parse_annotation(
            annotation_path,
            width,
            height,
            args.dataset,
            category_ids,
            args.skip_unknown,
        )
        unknown_counts.update(unknown)
        for obj in objects:
            obj['id'] = annotation_id
            obj['image_id'] = image_id
            coco['annotations'].append(obj)
            category_counts[obj['category_id']] += 1
            annotation_id += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(coco, ensure_ascii=False), encoding='utf-8')

    print(f'Images: {len(coco["images"])}')
    print(f'Annotations: {len(coco["annotations"])}')
    for name, category_id in category_ids.items():
        print(f'  {name}: {category_counts[category_id]}')
    if unknown_counts:
        print(f'Skipped unknown labels: {dict(unknown_counts)}')
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
