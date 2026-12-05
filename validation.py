from itertools import product

import torch

@torch.no_grad()
def window_starts(size, patch_size=64, stride=32):
    last = size - patch_size
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts

@torch.no_grad()
def predict_volume(model, scan, patch_size=64, stride=32):
    
    xs, ys, zs = [window_starts(size, patch_size=patch_size, stride=stride) for size in scan.shape[1:]]
    spatial_shape = scan.shape[1:]
    logit_sum = torch.zeros((3, *spatial_shape), dtype=torch.float32)
    hits = torch.zeros(spatial_shape, dtype=torch.int32)
    model_device = next(model.parameters()).device
    
    model.eval()

    with torch.inference_mode():
        for x, y, z in product(xs, ys, zs):
            region = (slice(x, x + patch_size), slice(y, y + patch_size), slice(z, z + patch_size))

            val_patch = scan[:, *region].unsqueeze(0).to(model_device)
            patch_logits = model(val_patch)[0].cpu()

            logit_sum[:, *region] += patch_logits
            hits[region] += 1

    assert (hits > 0).all(), "Some voxels were never covered"
    val_logits = logit_sum / hits
    
    return val_logits, hits

@torch.no_grad()
def dice_per_region(logits, target):
    pred = logits >= 0
    truth = target.cpu().bool()

    dims = (1, 2, 3)  # sum spatial axes, keeping the three regions.
    intersection = (pred & truth).sum(dim=dims)
    pred_count = pred.sum(dim=dims)
    true_count = truth.sum(dim=dims)
    total = pred_count + true_count

    dice = 2 * intersection / total.clamp_min(1)
    dice = dice.masked_fill(total == 0, float("nan"))

    return dice

def validate(model, val_pairs, load_case, patch_size=64, stride=32):
    case_scores = []

    for image_path, label_path in val_pairs:
        scan, target = load_case(image_path, label_path)
        logits, _ = predict_volume(
            model,
            scan,
            patch_size=patch_size,
            stride=stride,
        )
        case_scores.append(dice_per_region(logits, target))

    scores = torch.stack(case_scores)
    region_means = scores.nanmean(dim=0)
    scored_cases = (~scores.isnan()).sum(dim=0)

    return region_means, scored_cases