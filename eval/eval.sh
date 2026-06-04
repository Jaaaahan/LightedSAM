python evaluate.py \
    --image_path /path/to/Lighten_datasets/LIS/test_image \
    --mask_path /path/to/Lighten_datasets/LIS/mask \
    --checkpoint /path/to/pretrained_checkpoint/sam_vit_b.pth \
    --lighted_checkpoint /path/to/work_dirs/epoch.pth \
    --model_type vit_b \
    --device cuda \
    --output_dir ./result/LIS \
    --visualize False

python evaluate.py \
    --image_path /path/to/Lighten_datasets/LISU_LLRGBD_real/val_rgb_l \
    --mask_path /path/to/Lighten_datasets/LISU_LLRGBD_real/mask_val \
    --checkpoint /path/to/pretrained_checkpoint/sam_vit_b.pth \
    --lighted_checkpoint /path/to/work_dirs/epoch.pth \
    --model_type vit_b \
    --device cuda \
    --output_dir ./result/LISU \
    --visualize False

    