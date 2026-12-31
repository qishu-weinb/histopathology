"""Partition identity for resolution comparisons: ignore input_size only."""
import hashlib
import json


def partition_payload(manifest):
    size = manifest.get('input_size')
    if type(size) is not int or size <= 0:
        raise ValueError('分组清单缺少有效input_size。')
    if not {'train', 'val', 'class_to_idx', 'grouping'} <= manifest.keys():
        raise ValueError('分组清单字段不完整。')
    seen = {key: set() for key in ('source_id', 'file', 'group_id', 'patient_id')}
    for split in ('train', 'val', 'test'):
        items = manifest.get(split, [])
        for key in seen:
            values = [item[key] for item in items if item.get(key) is not None]
            unique = set(values)
            if key in ('source_id', 'file') and len(unique) != len(items):
                raise ValueError(f'{split}图片身份缺失或重复：{key}')
            if unique & seen[key]:
                raise ValueError(f'图片/分组/已知患者跨集合：{key}')
            seen[key].update(unique)
    return {key: value for key, value in manifest.items() if key != 'input_size'}


def partition_sha256(manifest):
    payload = json.dumps(partition_payload(manifest), ensure_ascii=False,
                         sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def validate_partition_reference(manifest, reference):
    if partition_payload(manifest) != partition_payload(reference):
        raise ValueError('冻结分组不一致；分辨率对照仅允许input_size改变。')
