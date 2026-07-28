import argparse
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from basicsr.models import create_model
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim
from basicsr.utils import FileClient, img2tensor, imfrombytes, imwrite, tensor2img
from basicsr.utils.options import parse


def parse_args():
    parser = argparse.ArgumentParser(description='Run NAFNet inference on an image folder.')
    parser.add_argument('-opt', '--opt', required=True, help='Path to the model option YAML.')
    parser.add_argument('--weights', required=True, help='Path to the checkpoint .pth file.')
    parser.add_argument('--input', required=True, help='Input image folder.')
    parser.add_argument('--gt', default=None, help='Optional GT image folder for PSNR/SSIM.')
    parser.add_argument('--output', required=True, help='Output folder.')
    parser.add_argument(
        '--exts',
        default='.png,.jpg,.jpeg,.bmp,.tif,.tiff',
        help='Comma-separated image extensions to scan.')
    parser.add_argument(
        '--suffix',
        default='',
        help='Suffix appended to output file names before the extension.')
    parser.add_argument(
        '--save-ext',
        default='.png',
        help='Output image extension. Use .png for lossless output by default.')
    parser.add_argument(
        '--recursive',
        action='store_true',
        help='Recursively scan the input folder and preserve subfolders in output.')
    parser.add_argument(
        '--param-key',
        default='auto',
        help="Checkpoint key to load. Use 'auto', 'params', 'params_ema', or 'none'.")
    parser.add_argument(
        '--non-strict',
        action='store_true',
        help='Load checkpoint with strict_load_g=false.')
    parser.add_argument('--crop-border', type=int, default=0, help='Crop border for PSNR/SSIM.')
    parser.add_argument('--test-y-channel', action='store_true', help='Calculate metrics on Y channel.')
    parser.add_argument('--cpu', action='store_true', help='Force CPU inference.')
    return parser.parse_args()


def normalize_exts(exts):
    normalized = []
    for ext in exts.split(','):
        ext = ext.strip().lower()
        if not ext:
            continue
        normalized.append(ext if ext.startswith('.') else f'.{ext}')
    return tuple(normalized)


def collect_images(input_dir, exts, recursive):
    iterator = input_dir.rglob('*') if recursive else input_dir.iterdir()
    return sorted(path for path in iterator if path.is_file() and path.suffix.lower() in exts)


def resolve_param_key(weights_path, requested):
    requested = requested.lower()
    if requested in {'none', 'root'}:
        return None
    if requested != 'auto':
        return requested

    checkpoint = torch.load(weights_path, map_location='cpu')
    try:
        if isinstance(checkpoint, dict):
            for key in ('params', 'params_ema', 'state_dict'):
                value = checkpoint.get(key)
                if isinstance(value, dict):
                    return key
            if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
                return None
    finally:
        del checkpoint
    return 'params'


def build_model(opt_path, weights_path, args):
    opt = parse(str(opt_path), is_train=False)
    opt['dist'] = False
    opt['num_gpu'] = 0 if args.cpu or not torch.cuda.is_available() else 1
    opt.setdefault('val', {})
    opt['path']['pretrain_network_g'] = str(weights_path)
    opt['path']['strict_load_g'] = not args.non_strict
    opt['path']['param_key'] = resolve_param_key(weights_path, args.param_key)
    return create_model(opt)


def read_image(file_client, image_path):
    img_bytes = file_client.get(str(image_path), None)
    img = imfrombytes(img_bytes, float32=True)
    return img2tensor(img, bgr2rgb=True, float32=True)


def read_image_uint8(file_client, image_path):
    img_bytes = file_client.get(str(image_path), None)
    return imfrombytes(img_bytes, float32=False)


def find_gt_path(gt_dir, rel_path, exts):
    gt_path = gt_dir / rel_path
    if gt_path.is_file():
        return gt_path

    for ext in exts:
        candidate = gt_path.with_suffix(ext)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'GT image not found for {rel_path} under {gt_dir}')


def infer_image(model, img_tensor):
    model.feed_data(data={'lq': img_tensor.unsqueeze(dim=0)})
    if model.opt['val'].get('grids', False):
        model.grids()
    model.test()
    if model.opt['val'].get('grids', False):
        model.grids_inverse()
    visuals = model.get_current_visuals()
    output = tensor2img([visuals['result']], rgb2bgr=True)
    del model.lq
    del model.output
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output


def main():
    args = parse_args()
    opt_path = Path(args.opt).expanduser().resolve()
    weights_path = Path(args.weights).expanduser().resolve()
    input_dir = Path(args.input).expanduser().resolve()
    gt_dir = Path(args.gt).expanduser().resolve() if args.gt else None
    output_dir = Path(args.output).expanduser().resolve()
    exts = normalize_exts(args.exts)
    save_ext = args.save_ext if args.save_ext.startswith('.') else f'.{args.save_ext}'

    if not opt_path.is_file():
        raise FileNotFoundError(f'Option file not found: {opt_path}')
    if not weights_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {weights_path}')
    if not input_dir.is_dir():
        raise NotADirectoryError(f'Input folder not found: {input_dir}')
    if gt_dir is not None and not gt_dir.is_dir():
        raise NotADirectoryError(f'GT folder not found: {gt_dir}')

    image_paths = collect_images(input_dir, exts, args.recursive)
    if not image_paths:
        raise RuntimeError(f'No input images found in {input_dir}')

    model = build_model(opt_path, weights_path, args)
    file_client = FileClient('disk')
    metric_results = []

    for image_path in tqdm(image_paths, unit='image'):
        rel_path = image_path.relative_to(input_dir)
        out_rel = rel_path.with_name(f'{rel_path.stem}{args.suffix}{save_ext}')
        out_path = output_dir / out_rel
        img_tensor = read_image(file_client, image_path)
        output = infer_image(model, img_tensor)
        imwrite(output, str(out_path))

        if gt_dir is not None:
            gt_path = find_gt_path(gt_dir, rel_path, exts)
            gt_img = read_image_uint8(file_client, gt_path)
            psnr = calculate_psnr(
                output,
                gt_img,
                crop_border=args.crop_border,
                test_y_channel=args.test_y_channel)
            ssim = calculate_ssim(
                output,
                gt_img,
                crop_border=args.crop_border,
                test_y_channel=args.test_y_channel,
                ssim3d=False)
            metric_results.append((psnr, ssim))

    print(f'Finished. Saved {len(image_paths)} images to {output_dir}')
    if metric_results:
        mean_psnr = sum(item[0] for item in metric_results) / len(metric_results)
        mean_ssim = sum(item[1] for item in metric_results) / len(metric_results)
        print(f'PSNR: {mean_psnr:.4f}, SSIM: {mean_ssim:.4f}')


if __name__ == '__main__':
    main()
