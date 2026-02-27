"""
Resume training from a checkpoint.
PyTorch equivalent of the JAX resume.py.

Usage
-----
python resume.py \
    --model_config    configs/models/fno2d-64-8m-hard-constraint.yaml \
    --dataset_config  configs/datasets/diffusion-sorption.yaml \
    --training_config configs/training/ds.yaml \
    --resume          ./checkpoints/step_00001000.pt
"""
from train import main

if __name__ == '__main__':
    main()   # --resume flag is parsed inside train.main()
