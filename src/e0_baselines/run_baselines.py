"""E0 baselines without training (B0 random init, B2 frozen ImageNet) and the E1 reference point.

B0 and B2 are scored on val and test and appended to results.json (gpu_minutes = 0).
The E1 reference (epoch 0 of the SSL curves: val mAP@R, linear probe, collapse stats of the
ImageNet backbone) is written to logs/e1_reference.json.

Run once:  python -m src.e0_baselines.run_baselines
"""
import json

from src.core.common import LOG_DIR, Evaluator, collapse_stats, embed, load_index_and_splits, resnet18_backbone, seed_everything

SEED = 0
cub, splits = load_index_and_splits()
ev = Evaluator(cub, splits)

seed_everything(SEED)
b0 = resnet18_backbone(pretrained=False)
for split in ("val", "test"):
    ev.evaluate_and_save(b0, "B0_random_init", split=split, init="scratch", loss="none",
                         label_fraction=0.0, epochs=0, gpu_minutes=0.0, seed=SEED)

b2 = resnet18_backbone(pretrained=True)
for split in ("val", "test"):
    ev.evaluate_and_save(b2, "B2_imagenet_frozen", split=split, init="imagenet", loss="none",
                         label_fraction=0.0, epochs=0, gpu_minutes=0.0, seed=SEED)

ref = {"val": ev.val_retrieval(b2), **ev.linear_probe(b2),
       "collapse_backbone_val": collapse_stats(embed(b2, ev.sets["val"])[0])}
LOG_DIR.mkdir(exist_ok=True)
(LOG_DIR / "e1_reference.json").write_text(json.dumps(ref, indent=2))
print("E1 reference (ImageNet backbone):", json.dumps(ref, indent=2))
