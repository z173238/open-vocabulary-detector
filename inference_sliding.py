#!/usr/bin/env python
"""
LAE-DINO Sliding Window Inference for Large Remote Sensing Images.
Splits the image into overlapping tiles, runs detection on each tile,
and merges results with NMS.
"""
import argparse
import os
import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmdet.registry import MODELS as MMDET_MODELS
from mmengine.registry import MODELS as MMENGINE_MODELS
from mmdet.structures import DetDataSample
from geo_export import export_detections_to_shapefile
import mmdet.models  # noqa

# Register mmdet data preprocessors in mmengine's MODELS
for _name in ['DetDataPreprocessor', 'MultiBranchDataPreprocessor',
              'BoxInstDataPreprocessor', 'ReIDDataPreprocessor',
              'TrackDataPreprocessor']:
    if _name in MMDET_MODELS.module_dict:
        MMENGINE_MODELS.register_module(
            name=_name, module=MMDET_MODELS.get(_name), force=True)


def parse_args():
    parser = argparse.ArgumentParser(description='LAE-DINO Sliding Window Inference')
    parser.add_argument('--image', type=str, required=True, help='Path to large image')
    parser.add_argument(
        '--config',
        default='mmdetection_lae/configs/lae_dino/'
                'lae_dino_swin-t_finetune_DIOR_optical.py',
        help='Path to config file')
    parser.add_argument(
        '--weights',
        default='work_dirs/lae_dino_swin-t_DIOR_optical/best.pth',
        help='Path to checkpoint')
    parser.add_argument('--texts', type=str, required=True,
                        help='Categories separated by " . "')
    parser.add_argument('--tile-size', type=int, default=1024, help='Tile size in pixels')
    parser.add_argument('--overlap', type=int, default=200, help='Overlap between tiles')
    parser.add_argument('--score-thr', type=float, default=0.3, help='Score threshold')
    parser.add_argument('--nms-thr', type=float, default=0.5, help='NMS IoU threshold for merging')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device')
    parser.add_argument('--out-dir', type=str, default='outputs', help='Output directory')
    parser.add_argument(
        '--shp-path', type=str, default=None,
        help='Output Shapefile path. Defaults to '
             '<out-dir>/<image>_detections.shp')
    return parser.parse_args()


def nms(boxes, scores, iou_threshold):
    """Simple NMS implementation."""
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou < iou_threshold]
    return keep


def class_aware_nms(boxes, scores, labels, iou_threshold):
    """Run NMS independently for each open-vocabulary class."""
    keep = []
    labels_array = np.asarray(labels)
    for label in dict.fromkeys(labels):
        class_indices = np.flatnonzero(labels_array == label)
        class_keep = nms(
            [boxes[i] for i in class_indices],
            [scores[i] for i in class_indices],
            iou_threshold,
        )
        keep.extend(class_indices[class_keep].tolist())
    return sorted(keep, key=lambda index: scores[index], reverse=True)


def get_color(idx):
    colors = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
        (0, 128, 255), (128, 0, 255), (255, 0, 128), (0, 255, 128),
        (128, 128, 255), (255, 128, 128), (128, 255, 128),
    ]
    return colors[idx % len(colors)]


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Ensure offline mode for local BERT loading
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')

    # Build model
    print(f"Loading config: {args.config}")
    cfg = Config.fromfile(args.config)

    # Resolve BERT path
    lang_model_name = cfg.model.language_model.name
    if lang_model_name.startswith('..'):
        config_file_dir = os.path.dirname(os.path.abspath(args.config))
        mmdet_lae_dir = os.path.dirname(os.path.dirname(config_file_dir))
        resolved = os.path.normpath(os.path.join(mmdet_lae_dir, lang_model_name))
        cfg.model.language_model.name = resolved
        print(f"Resolved BERT path: {resolved}")

    print("Building model...")
    model = MMDET_MODELS.build(cfg.model)
    print(f"Loading checkpoint: {args.weights}")
    checkpoint = torch.load(
        args.weights, map_location=args.device, weights_only=False)
    state_dict = checkpoint.get('state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(args.device)
    model.eval()

    texts = args.texts
    print(f"Detection categories: {texts}")

    # Load image
    print(f"Loading image: {args.image}")
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Image not found: {args.image}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    full_h, full_w = img.shape[:2]
    print(f"Image size: {full_w}x{full_h}")

    tile_size = args.tile_size
    overlap = args.overlap
    stride = tile_size - overlap

    # Calculate tile positions
    x_starts = list(range(0, max(1, full_w - overlap), stride))
    y_starts = list(range(0, max(1, full_h - overlap), stride))
    print(f"Tiles: {len(x_starts)}x{len(y_starts)} = {len(x_starts)*len(y_starts)} tiles")

    all_boxes = []
    all_scores = []
    all_labels = []

    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    tile_count = 0
    for y in y_starts:
        for x in x_starts:
            x2 = min(x + tile_size, full_w)
            y2 = min(y + tile_size, full_h)
            x1 = max(0, x2 - tile_size)
            y1 = max(0, y2 - tile_size)

            tile = img_rgb[y1:y2, x1:x2]
            tile_h, tile_w = tile.shape[:2]

            # Preprocess: resize keeping max 1333
            scale = 1333.0 / max(tile_h, tile_w)
            new_h, new_w = int(tile_h * scale), int(tile_w * scale)
            tile_resized = cv2.resize(tile, (new_w, new_h))
            tile_norm = (tile_resized.astype(np.float32) - mean) / std
            tile_tensor = torch.from_numpy(tile_norm).permute(2, 0, 1).unsqueeze(0).to(args.device)

            data_sample = DetDataSample()
            data_sample.text = texts
            data_sample.custom_entities = True
            data_sample.set_metainfo({
                'img_shape': (new_h, new_w),
                'ori_shape': (tile_h, tile_w),
                'scale_factor': (new_w / tile_w, new_h / tile_h),
                'batch_input_shape': (new_h, new_w),
                'img_path': args.image,
            })

            with torch.no_grad():
                results = model.predict(tile_tensor, [data_sample], rescale=True)

            pred = results[0].pred_instances
            if len(pred) > 0:
                scores = pred.scores.cpu().numpy()
                bboxes = pred.bboxes.cpu().numpy()
                labels = pred.labels.cpu().numpy()
                label_names = pred.label_names

                keep = scores >= args.score_thr
                scores = scores[keep]
                bboxes = bboxes[keep]
                label_names = [label_names[i] for i in range(len(label_names)) if keep[i]]

                for i in range(len(scores)):
                    # Convert tile coordinates to full image coordinates
                    bx1, by1, bx2, by2 = bboxes[i]
                    all_boxes.append([
                        bx1 + x1, by1 + y1,
                        bx2 + x1, by2 + y1,
                    ])
                    all_scores.append(scores[i])
                    all_labels.append(label_names[i])

            tile_count += 1
            if tile_count % 50 == 0:
                print(f"  Processed {tile_count}/{len(x_starts)*len(y_starts)} tiles, "
                      f"found {len(all_boxes)} detections so far")

    print(f"\nTotal raw detections: {len(all_boxes)}")

    if len(all_boxes) == 0:
        print("No objects detected.")
        shp_path = args.shp_path or os.path.join(
            args.out_dir,
            os.path.basename(args.image).rsplit('.', 1)[0] + '_detections.shp')
        shp_path, coordinate_mode = export_detections_to_shapefile(
            args.image, shp_path, [], [], [])
        print(f"Shapefile saved to: {shp_path} [{coordinate_mode}]")
        return

    # Merge duplicate tile detections without suppressing different classes.
    keep = class_aware_nms(
        all_boxes, all_scores, all_labels, args.nms_thr)
    final_boxes = [all_boxes[i] for i in keep]
    final_scores = [all_scores[i] for i in keep]
    final_labels = [all_labels[i] for i in keep]

    print(f"After NMS (IoU={args.nms_thr}): {len(final_boxes)} objects")

    # Print results
    for i in range(len(final_boxes)):
        print(f"  [{i+1}] {final_labels[i]}: {final_scores[i]:.3f} @ {final_boxes[i]}")

    # Draw results
    unique_labels = list(dict.fromkeys(final_labels))
    label_to_color = {label: get_color(i) for i, label in enumerate(unique_labels)}

    out_img = img.copy()
    for i in range(len(final_boxes)):
        x1, y1, x2, y2 = [int(v) for v in final_boxes[i]]
        color = label_to_color[final_labels[i]]
        cv2.rectangle(out_img, (x1, y1), (x2, y2), color, 3)
        label_text = f"{final_labels[i]}: {final_scores[i]:.2f}"
        font_scale = max(0.8, min(2.0, (x2 - x1) / 200))
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.rectangle(out_img, (x1, y1 - text_h - 10), (x1 + text_w + 8, y1), color, -1)
        cv2.putText(out_img, label_text, (x1 + 4, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    out_name = os.path.basename(args.image).rsplit('.', 1)[0] + '_detected.jpg'
    out_path = os.path.join(args.out_dir, out_name)
    cv2.imwrite(out_path, out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"\nResult saved to: {out_path}")

    shp_path = args.shp_path or os.path.join(
        args.out_dir,
        os.path.basename(args.image).rsplit('.', 1)[0] + '_detections.shp')
    shp_path, coordinate_mode = export_detections_to_shapefile(
        args.image, shp_path, final_boxes, final_scores, final_labels)
    print(f"Shapefile saved to: {shp_path} [{coordinate_mode}]")


if __name__ == '__main__':
    main()
