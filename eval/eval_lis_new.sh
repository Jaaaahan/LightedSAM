python evalcoco.py \
    --image_path /path/to/Lighten_datasets/LIS_new/JPEGImages \
    --mask_path /path/to/Lighten_datasets/LIS_new/test_masks \
    --checkpoint /path/to/pretrained_checkpoint/sam_vit_b.pth \
    --lighted_checkpoint /path/to/work_dirs/epoch.pth \
    --model_type vit_b \
    --device cuda \
    --output_dir ./result/LIS_new\
    --visualize False

python evalcoco.py \
    --image_path /path/to/Lighten_datasets/LIS_new/JPEGImages \
    --mask_path /path/to/Lighten_datasets/LIS_new/test_masks \
    --checkpoint /path/to/pretrained_checkpoint/sam_vit_b.pth \
    --lighted_checkpoint /path/to/work_dirs/epoch.pth \
    --model_type vit_b \
    --device cuda \
    --output_dir ./result/LIS_new \
    --visualize False