import nibabel as nib
import numpy as np
import torch

def normalize_scan(scan):
    normalized = scan.clone()

    for channel in normalized:
        foreground = channel != 0
        values = channel[foreground]

        if values.numel() == 0:
            continue

        mean = values.mean()
        std = values.std(unbiased=False).clamp_min(1e-6)
        channel[foreground] = (values - mean) / std

    return normalized

class TumorPatchDataset:
    def __init__(self, pairs, patch_size=64):
        self.pairs = pairs
        self.patch_size=patch_size
        
    def __len__(self):
        return len(self.pairs)
    
    def _load_case(self, image_path, labels_path):
        image = nib.load(image_path)
        mask = nib.load(labels_path)
        
        if image.shape[:3] != mask.shape:
            raise ValueError(f"Spatial shape mismatch: {image.shape[:3]} vs {mask.shape}")

        if not np.allclose(image.affine, mask.affine):
            raise ValueError(f"Image and mask affines differ for {image_path}")
        
        scan = torch.from_numpy(image.get_fdata(dtype=np.float32))
        scan = scan.permute(3, 0, 1, 2)
        
        normalized = normalize_scan(scan)
        mask_array = torch.from_numpy(np.asarray(mask.dataobj))
        
        whole_tumor = mask_array != 0
        tumor_core = (mask_array == 2) | (mask_array == 3)
        enhancing_tumor = mask_array == 3

        target = torch.stack([whole_tumor, tumor_core, enhancing_tumor], axis=0)
        
        return(normalized, target)
    
    def _sample_patch(self, scan, target, patch_size=64):
    
        spatial_shape = scan.shape[1:] #[x, y, z]
        if any(size < patch_size for size in spatial_shape):
            raise ValueError("Patch size exceeds a spatial dimension")
        
        tumor_coords = (target[0] > 0).nonzero()
        
        if len(tumor_coords) > 0 and torch.rand(()).item() < 0.5:
            index = torch.randint(len(tumor_coords), (1,)).item()
            center = tumor_coords[index]
            max_start = center.new_tensor(spatial_shape) - patch_size
            crop_start = (center - patch_size // 2).clamp_min(0)
            x, y, z = torch.minimum(crop_start, max_start).tolist()
        else:
            x, y, z = [
                torch.randint(size - patch_size + 1, (1,)).item()
                for size in spatial_shape
            ]

        scan_patch = scan[:, x:x+patch_size, y:y+patch_size, z:z+patch_size]      # (4, patch_size, patch_size, patch_size)
        target_patch = target[:, x:x+patch_size, y:y+patch_size, z:z+patch_size]  # (3, patch_size, patch_size, patch_size)
        
        return(scan_patch, target_patch)
    
    def __getitem__(self, index):
        
        image_path, label_path = self.pairs[index]
        
        scan, target = self._load_case(image_path, label_path)
        
        scan_patch, target_patch = self._sample_patch(scan, target, patch_size=self.patch_size)
        
        return (scan_patch, target_patch.float())