#!/usr/bin/env python
"""
LAE-DINO Open-Vocabulary Object Detection Inference Script
Supports zero-shot detection on remote sensing images with custom text prompts.

Examples:
    # Remote sensing detection with custom categories
    python inference.py --image test.jpg \\
        --texts 'airplane . ship . vehicle . bridge . harbor . storage tank'

    # Natural image detection
    python inference.py --image demo/demo.jpg \\
        --texts 'person . car . dog . bicycle . truck'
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

# Force import all mmdet models to register LAEDINO, LAEDINOHead, etc.
import mmdet.models  # noqa

# Register mmdet data preprocessors in mmengine's MODELS registry
# (mmengine BaseModel.__init__ uses its own MODELS registry internally)
for _name in ['DetDataPreprocessor', 'MultiBranchDataPreprocessor',
              'BoxInstDataPreprocessor', 'ReIDDataPreprocessor',
              'TrackDataPreprocessor']:
    if _name in MMDET_MODELS.module_dict:
        MMENGINE_MODELS.register_module(
            name=_name, module=MMDET_MODELS.get(_name), force=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description='LAE-DINO Open-Vocabulary Object Detection')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--config', type=str,
                        default='mmdetection_lae/configs/lae_dino/'
                                'lae_dino_swin-t_finetune_DIOR_optical.py',
                        help='Path to config file')
    parser.add_argument('--weights', type=str,
                        default='work_dirs/lae_dino_swin-t_DIOR_optical/'
                                'best.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--texts', type=str,
                        default='airplane . ship . vehicle . bridge . harbor . storage tank',
                        help='Text prompt: categories separated by " . "')
    parser.add_argument('--score-thr', type=float, default=0.3,
                        help='Score threshold for filtering detections')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device for inference')
    parser.add_argument('--out-dir', type=str, default='outputs',
                        help='Output directory for visualization')
    parser.add_argument(
        '--shp-path', type=str, default=None,
        help='Output Shapefile path. Defaults to '
             '<out-dir>/<image>_detections.shp')
    return parser.parse_args()


def get_color(idx):
    """Generate a consistent color for each class index."""
    colors = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
        (0, 128, 255), (128, 0, 255), (255, 0, 128), (0, 255, 128),
        (128, 128, 255), (255, 128, 128), (128, 255, 128), (128, 128, 0),
    ]
    return colors[idx % len(colors)]


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Build model
    print(f"Loading config: {args.config}")
    cfg = Config.fromfile(args.config)

    # Resolve BERT model path — the config uses a relative path '../weights/bert-base-uncased'
    # which is relative to the mmdetection_lae directory (the original working dir for the project).
    # We resolve it to an absolute path so it works regardless of CWD.
    lang_model_name = cfg.model.language_model.name
    if lang_model_name.startswith('..'):
        # The config expects to run from mmdetection_lae/, resolve relative to config file's grandparent
        config_file_dir = os.path.dirname(os.path.abspath(args.config))
        # configs/lae_dino/ -> mmdetection_lae/
        mmdet_lae_dir = os.path.dirname(os.path.dirname(config_file_dir))
        resolved = os.path.normpath(os.path.join(mmdet_lae_dir, lang_model_name))
        cfg.model.language_model.name = resolved
        print(f"Resolved BERT path: {resolved}")

    # Fix for newer huggingface_hub: override the tokenizer loading to use local files only.
    # Newer transformers/huggingface_hub versions reject local paths for AutoTokenizer.
    import os as _os
    _os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    _os.environ.setdefault('HF_HUB_OFFLINE', '1')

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
    h, w = img.shape[:2]

    # Preprocess: resize to max 1333, normalize with ImageNet stats
    scale = 1333.0 / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img_rgb, (new_w, new_h))

    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    img_normalized = (img_resized.astype(np.float32) - mean) / std
    img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor.to(args.device)

    # Create data sample with required metadata
    data_sample = DetDataSample()
    data_sample.text = texts
    data_sample.custom_entities = True
    data_sample.set_metainfo({
        'img_shape': (new_h, new_w),
        'ori_shape': (h, w),
        'scale_factor': (new_w / w, new_h / h),
        'batch_input_shape': (new_h, new_w),
        'img_path': args.image,
    })

    # Run inference
    print("Running inference...")
    with torch.no_grad():
        results = model.predict(img_tensor, [data_sample], rescale=True)

    pred_instances = results[0].pred_instances

    if len(pred_instances) == 0:
        print("No objects detected.")
        shp_path = args.shp_path or os.path.join(
            args.out_dir,
            os.path.basename(args.image).rsplit('.', 1)[0] + '_detections.shp')
        shp_path, coordinate_mode = export_detections_to_shapefile(
            args.image, shp_path, [], [], [])
        print(f"Shapefile saved to: {shp_path} [{coordinate_mode}]")
        return

    scores = pred_instances.scores.cpu().numpy()
    bboxes = pred_instances.bboxes.cpu().numpy()
    label_names = pred_instances.label_names

    # Filter by score threshold
    keep = scores >= args.score_thr
    scores = scores[keep]
    bboxes = bboxes[keep]
    label_names = [label_names[i] for i in range(len(label_names)) if keep[i]]

    if len(scores) == 0:
        print(f"No objects above score threshold {args.score_thr}.")
        shp_path = args.shp_path or os.path.join(
            args.out_dir,
            os.path.basename(args.image).rsplit('.', 1)[0] + '_detections.shp')
        shp_path, coordinate_mode = export_detections_to_shapefile(
            args.image, shp_path, [], [], [])
        print(f"Shapefile saved to: {shp_path} [{coordinate_mode}]")
        return

    print(f"\nDetected {len(scores)} objects:")
    for i in range(len(scores)):
        print(f"  [{i+1}] {label_names[i]}: {scores[i]:.3f} @ {bboxes[i].tolist()}")

    # Draw results with consistent colors per class
    unique_labels = list(dict.fromkeys(label_names))  # preserve order, deduplicate
    label_to_color = {label: get_color(i) for i, label in enumerate(unique_labels)}

    out_img = img.copy()
    for i in range(len(scores)):
        x1, y1, x2, y2 = bboxes[i].astype(int)
        color = label_to_color[label_names[i]]
        cv2.rectangle(out_img, (x1, y1), (x2, y2), color, 2)
        label_text = f"{label_names[i]}: {scores[i]:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out_img, (x1, y1 - text_h - 6),
                      (x1 + text_w + 4, y1), color, -1)
        cv2.putText(out_img, label_text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    out_name = os.path.basename(args.image).rsplit('.', 1)[0] + '_detected.jpg'
    out_path = os.path.join(args.out_dir, out_name)
    cv2.imwrite(out_path, out_img)
    print(f"\nResult saved to: {out_path}")

    shp_path = args.shp_path or os.path.join(
        args.out_dir,
        os.path.basename(args.image).rsplit('.', 1)[0] + '_detections.shp')
    shp_path, coordinate_mode = export_detections_to_shapefile(
        args.image, shp_path, bboxes, scores, label_names)
    print(f"Shapefile saved to: {shp_path} [{coordinate_mode}]")


if __name__ == '__main__':
    main()
