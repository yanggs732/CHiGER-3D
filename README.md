# CHiGER-3D

Cross-view Hierarchical Geometry-Evidence Relation Transformer for unified 3D scene understanding, including object--part recognition, spatial and functional relations, and camera-aware open-vocabulary Gaussian segmentation.

## Setup

```bash
pixi install
```

Datasets and model weights are not included. Place the GroundingDINO weight at `models/groundingdino_swint_ogc.pth`; Hugging Face models are downloaded on first use. Supply trained GNN and Gaussian checkpoints through the command line or configuration files.

## Scene reconstruction

```bash
pixi run python examples/run_fungraph3d.py \
  --dataset-root /path/to/FunGraph3D \
  --scene 0kitchen --video video0 \
  --config configs/scene_mapping.yaml
```

Use `run_funthor.py`, `run_scenefun3d.py`, or `run_rio3dssg.py` for the other supported datasets.

## Relation inference

```bash
pixi run python examples/infer_relation_scene_graph.py \
  --input output/<run>/object_scene_graph/frame_final_objects.pkl.gz \
  --output output/<run>/relations \
  --config configs/relation_inference.yaml
```

GNN training uses `scripts/train_chiger_relation_gnn.py`. Functional-pair training and Qwen-assisted inference use `scripts/train_functional_pair_chiger.py` and `scripts/infer_functional_relations_chiger_qwen.py`.

## Open-vocabulary segmentation

```bash
pixi run python scripts/train_ref_lerf_field.py \
  --scene /path/to/scene \
  --rgb-checkpoint /path/to/rgb_gaussians.pth \
  --output output/referring_field.pt

pixi run python scripts/render_query.py \
  --dataset /path/to/semantic_dataset \
  --rgb-checkpoint /path/to/rgb_gaussians.pth \
  --field-checkpoint output/referring_field.pt \
  --query "the cabinet handle" \
  --output output/query_mask.png
```

Released under the MIT License.
