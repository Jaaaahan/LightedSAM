import os

def parse_did_1080_list(dataset_config):
    """
    根据配置解析 DID_1080 数据集的目录结构，生成每个视频子目录的数据集配置。
    :param dataset_config: dict, 包含数据集配置信息，例如根目录和文件扩展名。
    :return: dataset_list: 包含所有视频子目录的数据集配置列表。
    """
    root_dir = dataset_config["root_dir"]
    train_list_path = dataset_config["train_list"]
    gt_folder = dataset_config["gt_folder"]
    input_folder = dataset_config["input_folder"]
    im_ext = dataset_config["im_ext"]
    gt_ext = dataset_config["gt_ext"]

    # 检查 train_list 文件是否存在
    if not os.path.exists(train_list_path):
        raise FileNotFoundError(f"Train list file not found: {train_list_path}")

    # 解析 train_list 文件
    with open(train_list_path, "r") as f:
        video_dirs = [line.strip() for line in f.readlines()]

    # 构建每个视频子目录的数据集配置
    dataset_list = []
    for video_dir in video_dirs:
        input_dir = os.path.join(root_dir, input_folder, video_dir)
        gt_dir = os.path.join(root_dir, gt_folder, video_dir)

        if not os.path.exists(input_dir) or not os.path.exists(gt_dir):
            print(f"Warning: Missing directory for video: {video_dir}")
            continue

        dataset_list.append({
            "name": f"dataset_{video_dir}",
            "im_dir": input_dir,
            "gt_dir": gt_dir,
            "im_ext": im_ext,
            "gt_ext": gt_ext
        })

    return dataset_list
