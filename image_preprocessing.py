"""Deterministic whole-image geometry; no cropping or learned statistics."""
from torchvision import transforms
from torchvision.transforms import functional as TF
import torch


class ResizePadSquare:
    """Resize the long edge to size, then centre on a white square (RGB PIL)."""
    def __init__(self, size):
        if size <= 0:
            raise ValueError('size must be positive')
        self.size = size

    def __call__(self, image):
        width, height = image.size
        scale = self.size / max(width, height)
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))
        image = TF.resize(image, [new_height, new_width], antialias=True)
        left, top = (self.size-new_width)//2, (self.size-new_height)//2
        return TF.pad(image, [left, top, self.size-new_width-left,
                              self.size-new_height-top], fill=(255, 255, 255))


def resize_transform(size, mode='stretch'):
    if mode == 'stretch':
        return transforms.Resize((size, size))
    if mode == 'letterbox':
        return ResizePadSquare(size)
    raise ValueError(f'Unknown resize mode: {mode}')


def preprocessing_metadata(mode='stretch'):
    return {'resize_mode': mode, 'version': 1,
            'padding_rgb': [255, 255, 255] if mode == 'letterbox' else None}


class GlobalLocalTransform:
    """One source image -> global and four quadrants, with replayed augmentation.

    The first view and CPU random stream match the original global transform.
    Only torchvision transforms using the torch CPU RNG are supported here.
    """
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        width, height = image.size
        if min(width, height) < 2:
            raise ValueError('Source image is too small for a 2x2 grid.')
        x, y = width//2, height//2
        boxes = [(0, 0, x, y), (x, 0, width, y), (0, y, x, height), (x, y, width, height)]
        before = torch.get_rng_state()
        views = [self.transform(image)]
        after = torch.get_rng_state()
        try:
            for box in boxes:
                torch.set_rng_state(before)
                views.append(self.transform(image.crop(box)))
        finally:
            torch.set_rng_state(after)
        return torch.stack(views)
