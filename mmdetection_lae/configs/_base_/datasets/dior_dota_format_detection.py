dataset_type = 'CocoDataset'
backend_args = None
data_root = '{{$DIOR_DATA_ROOT:../data/DIOR_dota_format/}}'

classes = (
    'airplane', 'airport', 'ground track field', 'harbor', 'baseball field',
    'overpass', 'basketball court', 'ship', 'bridge', 'stadium',
    'storage tank', 'tennis court', 'expressway service area',
    'train station', 'expressway toll station', 'vehicle', 'golf field',
    'windmill', 'chimney', 'dam',
)
metainfo = dict(classes=classes)

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomFlip',
        prob=0.75,
        direction=['horizontal', 'vertical', 'diagonal']),
    dict(
        type='RandomChoiceResize',
        scales=[
            (640, 1333), (704, 1333), (768, 1333),
            (832, 1333), (896, 1333), (960, 1333),
        ],
        keep_ratio=True),
    dict(
        type='PackDetInputs',
        meta_keys=(
            'img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor',
            'flip', 'flip_direction', 'text', 'custom_entities',
        ))
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='FixScaleResize', scale=(800, 1333), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=(
            'img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor',
            'text', 'custom_entities',
        ))
]

train_dataset = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='train/annotations_hbb.json',
    data_prefix=dict(img='train/images/'),
    metainfo=metainfo,
    filter_cfg=dict(filter_empty_gt=True, min_size=16),
    pipeline=train_pipeline,
    return_classes=True,
    backend_args=backend_args,
)

val_dataset = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='val/annotations_hbb.json',
    data_prefix=dict(img='val/images/'),
    metainfo=metainfo,
    test_mode=True,
    pipeline=test_pipeline,
    return_classes=True,
    backend_args=backend_args,
)

train_dataloader = dict(
    batch_size=2,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=train_dataset,
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=val_dataset,
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'val/annotations_hbb.json',
    metric='bbox',
    classwise=True,
    format_only=False,
    backend_args=backend_args,
)
test_evaluator = val_evaluator
