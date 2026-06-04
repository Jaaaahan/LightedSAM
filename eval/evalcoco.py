import os
import argparse
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import matplotlib.pyplot as plt
import cv2
import random
from typing import Dict, List, Tuple

from segment_anything_training import sam_model_registry
from segment_anything_training.modeling import TwoWayTransformer, MaskDecoder

from utils.dataloader import get_im_gt_name_dict, create_dataloaders, RandomHFlip, Resize, LargeScaleJitter
from utils.loss_mask import loss_masks
import utils.misc as misc
#from segment_anything_training.modeling import My_Conv
#from segment_anything_training.modeling.FFC.ffc import *
from segment_anything_training.modeling.spectrumblock import SpectrumAdapter

import os
from tqdm import tqdm
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7" # 只能看到1，2，3
class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x

class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x
    
class LightedMaskDecoder(MaskDecoder):
    def __init__(self, model_type):
        super().__init__(transformer_dim=256,
                        transformer=TwoWayTransformer(
                                depth=2,
                                embedding_dim=256,
                                mlp_dim=2048,
                                num_heads=8,
                            ),
                        num_multimask_outputs=3,
                        activation=nn.GELU,
                        iou_head_depth= 3,
                        iou_head_hidden_dim= 256,)
        assert model_type in ["vit_b","vit_l","vit_h"]
        
        checkpoint_dict = {"vit_b":"/path/to/pretrained_checkpoint/sam_vit_b_maskdecoder.pth",
                           "vit_l":"/path/to/pretrained_checkpoint/sam_vit_l_maskdecoder.pth",
                           'vit_h':"/path/to/pretrained_checkpoint/sam_vit_h_maskdecoder.pth"}
        checkpoint_path = checkpoint_dict[model_type]
        self.load_state_dict(torch.load(checkpoint_path))
        print("Lighted Decoder init from SAM MaskDecoder")
        for n,p in self.named_parameters():
            p.requires_grad = False

        transformer_dim=256
        vit_dim_dict = {"vit_b":768,"vit_l":1024,"vit_h":1280}
        vit_dim = vit_dim_dict[model_type]

        self.hf_token = nn.Embedding(1, transformer_dim)
        self.hf_mlp = MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
        self.num_mask_tokens = self.num_mask_tokens + 1
        self.spectrumAdapter = SpectrumAdapter(input_channels=transformer_dim,output_channels=transformer_dim)
        self.feature_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim*2, transformer_dim // 2, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 2),
            nn.GELU(),
            nn.ConvTranspose2d(transformer_dim // 2, transformer_dim // 4, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
            nn.GELU()
        )
    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict masks given image and prompt embeddings.

        Arguments:
          image_embeddings (torch.Tensor): the embeddings from the ViT image encoder
          image_pe (torch.Tensor): positional encoding with the shape of image_embeddings
          sparse_prompt_embeddings (torch.Tensor): the embeddings of the points and boxes
          dense_prompt_embeddings (torch.Tensor): the embeddings of the mask inputs
          multimask_output (bool): Whether to return multiple masks or a single
            mask.

        Returns:
          torch.Tensor: batched predicted Lighted-SAM masks
        """
        batch_len = len(image_embeddings)
        masks = []
        iou_preds = []
        for i_batch in range(batch_len):
            mask, iou_pred = self.predict_masks(
                image_embeddings=image_embeddings[i_batch].unsqueeze(0),
                image_pe=image_pe[i_batch],
                sparse_prompt_embeddings=sparse_prompt_embeddings[i_batch],
                dense_prompt_embeddings=dense_prompt_embeddings[i_batch],
            )
            masks.append(mask)
            iou_preds.append(iou_pred)
        masks = torch.cat(masks,0)
        iou_preds = torch.cat(iou_preds,0)

        # Select the correct mask or masks for output
        if multimask_output:
            # mask with highest score
            mask_slice = slice(1,self.num_mask_tokens-1)
            iou_preds = iou_preds[:, mask_slice]
            iou_preds, max_iou_idx = torch.max(iou_preds,dim=1)
            iou_preds = iou_preds.unsqueeze(1)
            masks_multi = masks[:, mask_slice, :, :]
            masks_sam = masks_multi[torch.arange(masks_multi.size(0)),max_iou_idx].unsqueeze(1)
        else:
            # singale mask output, default
            mask_slice = slice(0, 1)
            masks_sam = masks[:,mask_slice]
        return masks_sam
    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts masks. See 'forward' for more details."""

        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight, self.hf_token.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        # Expand per-image data in batch direction to be per-mask
        src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0) 
        src = src + dense_prompt_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape

        # Run the transformer
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]
        lighted_token_out = hs[:,-1, :]
        lighted_feature = self.spectrumAdapter(image_embeddings, lighted_token_out)
        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, c, h, w)

        src= torch.cat((src,lighted_feature),dim=1) 
        upscaled_embedding_sam = self.feature_upscaling(src)
        hyper_in_list: List[torch.Tensor] = []
        for i in range(self.num_mask_tokens):
            if i < 4:
                hyper_in_list.append(self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :]))
            else:
                hyper_in_list.append(self.hf_mlp(mask_tokens_out[:, i, :]))

        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding_sam.shape

        masks = (hyper_in[:,:4] @ upscaled_embedding_sam.view(b, c, h * w)).view(b, -1, h, w)        
        iou_pred = self.iou_prediction_head(iou_token_out)

        return masks, iou_pred

# 评估指标计算函数
def compute_iou(preds, target):
    preds = (preds > 0).float()
    target = (target > 0).float()
    intersection = (preds * target).sum(dim=(1,2,3))
    union = preds.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean().item()

def compute_boundary_iou(preds, target):
    from skimage.segmentation import find_boundaries
    preds = (preds > 0).float()
    target = (target > 0).float()
    preds_boundaries = torch.from_numpy(np.stack([find_boundaries(p.cpu().numpy()[0]) for p in preds])).to(preds.device).float()
    target_boundaries = torch.from_numpy(np.stack([find_boundaries(t.cpu().numpy()[0]) for t in target])).to(target.device).float()
    preds_boundaries = preds_boundaries.unsqueeze(1)
    target_boundaries = target_boundaries.unsqueeze(1)
    intersection = (preds_boundaries * target_boundaries).sum(dim=(1,2,3))
    union = preds_boundaries.sum(dim=(1,2,3)) + target_boundaries.sum(dim=(1,2,3)) - intersection
    boundary_iou = (intersection + 1e-6) / (union + 1e-6)
    return boundary_iou.mean().item()

def compute_ap(iou_list, thresholds=[0.5, 0.75]):
    ap_values = {}
    for threshold in thresholds:
        ap_values[threshold] = np.mean([1 if iou >= threshold else 0 for iou in iou_list])
    return ap_values

import numpy as np

def compute_ap_all(iou_list, thresholds=[0.5, 0.75]):
    """
    Calculate Average Precision (AP) for given IoU thresholds.

    Parameters:
    - iou_list: List of lists containing IoU values (variable length per sample).
    - thresholds: List of IoU thresholds for AP calculation.

    Returns:
    - A dictionary containing AP values for each threshold.
    """
    ap_results = {}

    for threshold in thresholds:
        tp_ratios = []
        for iou in iou_list:
            if len(iou) > 0:
                tp = sum(i >= threshold for i in iou)  # Count True Positives
                tp_ratios.append(tp / len(iou))  # Normalize by available IoUs

        ap_results[f'AP{int(threshold * 100)}'] = np.mean(tp_ratios) if tp_ratios else 0.0

    return ap_results

# def compute_ap(iou_list, thresholds=[0.5, 0.75]):
#     ap_list = []
#     for threshold in thresholds:
#         tp = sum(iou >= threshold for iou in iou_list)
#         fp = sum(iou < threshold for iou in iou_list)
#         fn = 0  # 假设每张图片都有目标
#         precision = tp / (tp + fp + 1e-6)
#         recall = tp / (tp + fn + 1e-6)
#         ap = precision  # 在单一阈值下，AP等于Precision
#         ap_list.append(ap)
#     return ap_list

def visualize_results(image, mask_pred, mask_gt, save_path):
    plt.figure(figsize=(15,5))
    plt.subplot(1,3,1)
    plt.imshow(image)
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.imshow(mask_gt, cmap='gray')
    plt.title('Ground Truth Mask')
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.imshow(mask_pred, cmap='gray')
    plt.title('Predicted Mask')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_results_to_txt(category_results, all_iou_list, thresholds, results_dir):
    # 保存每个类别结果
    for category, results in category_results.items():
        output_category_dir = os.path.join(results_dir, category)
        os.makedirs(output_category_dir, exist_ok=True)

        with open(os.path.join(output_category_dir, 'evaluation_results.txt'), 'w') as f:
            f.write(f"Mean IoU: {results['mean_iou']:.4f}\n")
            for threshold in thresholds:
                f.write(f"AP at IoU={int(threshold * 100)}%: {results['ap_values'][threshold]:.4f}\n")

    # 扁平化 all_iou_list 后计算总体AP
    flat_iou_list = [iou for sublist in all_iou_list for iou in sublist]
    ap_values_all = compute_ap(flat_iou_list, thresholds)

    total_results_path = os.path.join(results_dir, "total_evaluation_results.txt")
    with open(total_results_path, "w") as f:
        for category, results in category_results.items():
            f.write(f"Category: {category}\n")
            f.write(f"  Mean IoU: {results['mean_iou']:.4f}\n")
            for threshold, ap in results["ap_values"].items():
                f.write(f"  AP@{threshold}: {ap:.4f}\n")
            f.write("\n")

        avg_iou = np.mean([category["mean_iou"] for category in category_results.values()])
        avg_ap = {threshold: np.mean([category["ap_values"][threshold] for category in category_results.values()]) for threshold in thresholds}

        f.write(f"Average Mean IoU: {avg_iou:.4f}\n")
        for threshold, ap in avg_ap.items():
            f.write(f"Average AP@{threshold}: {ap:.4f}\n")

    print(f"Results saved to {results_dir}")


def main():
    parser = argparse.ArgumentParser(description='Model Evaluation Script')
    parser.add_argument('--image_path', type=str, default='/path/to/eval/data/LOL3/im', help='Path to the input images')
    parser.add_argument('--mask_path', type=str, default='/path/to/eval/data/LOL3/gt', help='Path to the ground truth masks')
    parser.add_argument('--model_type', type=str, default='vit_b', help='Model type: vit_h, vit_l, or vit_b')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to the SAM checkpoint')
    parser.add_argument('--lighted_checkpoint', type=str, required=True, help='Path to the Lighted decoder checkpoint')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run the evaluation on')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results', help='Directory to save the results')
    parser.add_argument('--visualize', type = bool, help='Whether to save visualization images')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载模型
    device = torch.device(args.device)
    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint).to(device)
    lighted_decoder = LightedMaskDecoder(args.model_type).to(device)
    lighted_decoder.load_state_dict(torch.load(args.lighted_checkpoint, map_location=device))

    sam.eval()
    lighted_decoder.eval()

        # 获取所有类别
    categories = os.listdir(args.mask_path)  # 获取所有类别文件夹

    all_iou_list = []  # 用于存储所有类别的IoU
    all_boundary_iou_list = []  # 用于存储所有类别的IoU
    all_ap_values = {0.5: [], 0.75: []}

    results_dir = os.path.join(args.output_dir, "total_results")
    os.makedirs(results_dir, exist_ok=True)

    # 准备 combined_results 文件夹
    combined_results_dir = os.path.join(args.output_dir, "combined_image_results")
    os.makedirs(combined_results_dir, exist_ok=True)

    # 用于存储类别结果的字典
    category_results = {}
    for category in categories:
        gt_dir = os.path.join(args.mask_path,category)
        output_category_dir = os.path.join(args.output_dir, category)
        os.makedirs(output_category_dir, exist_ok=True)
        # 创建数据集
        dataset = {
            "name": "EvaluationDataset",
            "im_dir": args.image_path,
            "gt_dir": gt_dir,
            "im_ext": ".JPG",  # 根据实际情况修改
            "gt_ext": ".png"   # 根据实际情况修改
        }
        im_gt_list = get_im_gt_name_dict([dataset], flag="valid")
        dataloaders, _ = create_dataloaders(im_gt_list,
                                            my_transforms=[Resize([1024, 1024])],
                                            batch_size=1,
                                            training=False)

    # 开始评估
        iou_list = []
        boundary_iou_list = []
        thresholds = [0.5, 0.75]
        ap_results = {t: [] for t in thresholds}
        counter = 0
        #max_data = 5 # 只处理前5个数据
        with torch.no_grad():
            for data in tqdm(dataloaders[0]):
                counter += 1
                # if counter > max_data:
                #     break
                #print(data) #image,label,shape
                inputs = data['image'].to(device)
                labels = data['label'].to(device)
                shapes = data['shape']  # 原始尺寸

                # 准备输入数据
                imgs = inputs.permute(0, 2, 3, 1).cpu().numpy()
                batched_input = []
                labels_box = misc.masks_to_boxes(labels[:,0,:,:])
                labels_256 = F.interpolate(labels, size=(256, 256), mode='bilinear')
                labels_noisemask = misc.masks_noise(labels_256)
                try:
                    labels_points = misc.masks_sample_points(labels[:,0,:,:])
                    input_keys = ['box','point','noise_mask']
                except:
                    # 如果采样点不足，使用其他提示
                    input_keys = ['box','noise_mask']

                for b_i in range(len(imgs)):
                    dict_input = dict()
                    input_image = torch.as_tensor(imgs[b_i].astype(dtype=np.uint8), device=device).permute(2, 0, 1).contiguous()
                    dict_input['image'] = input_image
                    input_type = random.choice(input_keys)
                    if input_type == 'box':
                        dict_input['boxes'] = labels_box[b_i:b_i+1]
                    elif input_type == 'point':
                        point_coords = labels_points[b_i:b_i+1]
                        dict_input['point_coords'] = point_coords
                        dict_input['point_labels'] = torch.ones(point_coords.shape[1], device=device)[None,:]
                    elif input_type == 'noise_mask':
                        dict_input['mask_inputs'] = labels_noisemask[b_i:b_i+1]
                    else:
                        raise NotImplementedError
                    dict_input['original_size'] = shapes[b_i].numpy().tolist()
                    batched_input.append(dict_input)

                # 通过SAM模型
                batched_output, interm_embeddings = sam(batched_input, multimask_output=False)
                batch_len = len(batched_output)
                encoder_embedding = torch.cat([batched_output[i]['encoder_embedding'] for i in range(batch_len)], dim=0)
                image_pe = [batched_output[i]['image_pe'] for i in range(batch_len)]
                sparse_embeddings = [batched_output[i]['sparse_embeddings'] for i in range(batch_len)]
                dense_embeddings = [batched_output[i]['dense_embeddings'] for i in range(batch_len)]

                # 通过Lighted Decoder
                masks_lighted = lighted_decoder(
                    image_embeddings=encoder_embedding,
                    image_pe=image_pe,
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False,
                )
                masks_sum = masks_lighted

                # 计算指标
                preds = F.interpolate(masks_sum, size=labels.shape[2:], mode='bilinear', align_corners=False)
                iou = compute_iou(preds, labels)
                # print(f"preds is {preds.shape}")
                # print(f"labels is {labels.shape}")
                boundary_iou = compute_boundary_iou(preds, labels)
                iou_list.append(iou)
                boundary_iou_list.append(boundary_iou)

                # 计算AP
                for threshold in thresholds:
                    if iou >= threshold:
                        ap_results[threshold].append(1)
                    else:
                        ap_results[threshold].append(0)

                # 可视化结果
                if args.visualize:
                    for b_i in range(len(imgs)):
                        img = imgs[b_i].astype(np.uint8)
                        mask_pred = (preds[b_i] > 0).cpu().numpy().squeeze()
                        mask_gt = (labels[b_i] > 0).cpu().numpy().squeeze()

                        # 使用数据集中图像的实际文件名
                        original_image_path = data['ori_im_path'][b_i]  # 假设'data'字典中有'im_path'键
                        #print(original_image_path)
                        image_filename = os.path.basename(original_image_path)  # 获取文件名
                        save_filename = os.path.splitext(image_filename)[0] + '.png'  # 替换扩展名为'_result.png'

                        image_folder = os.path.join(combined_results_dir,category)
                        os.makedirs(image_folder, exist_ok=True)
                        save_path = os.path.join(image_folder,save_filename)

                        visualize_results(img, mask_pred, mask_gt, save_path)

        # 计算平均指标
        mean_iou = np.mean(iou_list)
        mean_boundary_iou = np.mean(boundary_iou_list)
        ap_values = {threshold: np.mean(ap_results[threshold]) for threshold in thresholds}
        all_iou_list.append(iou_list)
        all_boundary_iou_list.append(boundary_iou_list)

        # 打印结果
        print(f"Mean IoU: {mean_iou:.4f}")
        print(f"Mean Boundary IoU: {mean_boundary_iou:.4f}")
        for threshold in thresholds:
            print(f"AP at IoU={int(threshold*100)}%: {ap_values[threshold]:.4f}")
        
        with open(os.path.join(output_category_dir, "evaluation_results.txt"), "w") as f:
            f.write(f"Mean IoU: {mean_iou:.4f}\n")
            for threshold, ap in ap_values.items():
                f.write(f"AP@{threshold}: {ap:.4f}\n")
                # 更新总的 AP 值
        for threshold, ap in ap_values.items():
            all_ap_values[threshold].append(ap)

    mean_iou_all = np.sum([np.sum(item) for item in all_iou_list]) / np.sum([len(item) for item in all_iou_list])

    mean_boundary_iou_all = np.sum([np.sum(item) for item in all_boundary_iou_list]) / np.sum([len(item) for item in all_boundary_iou_list])

    print(f"Total Mean IoU: {mean_iou_all:.4f}")
    print(f"Total boundary Mean IoU: {mean_boundary_iou_all:.4f}")
    print(all_iou_list)
    ap_values_all = compute_ap_all(all_iou_list)
    for threshold, ap in ap_values_all.items():
        print(f"Total AP@{threshold}: {ap:.4f}")

     # 保存总评估结果
    total_results_dir = os.path.join(args.output_dir, "total_results")
    total_eval_path = os.path.join(total_results_dir, "total_evaluation_results.txt")
    with open(total_eval_path, "w") as f:
        f.write(f"Total Mean IoU: {mean_iou_all:.4f}\n")
        f.write(f"Total Mean BIoU: {mean_boundary_iou_all:.4f}\n")
        for threshold, ap in ap_values_all.items():
            f.write(f"Total AP@{threshold}: {ap:.4f}\n")




if __name__ == '__main__':
    main()
