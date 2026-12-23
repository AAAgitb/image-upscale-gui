import torch
import numpy as np
from PIL import Image
from upcunet_v3 import RealWaifuUpScaler
import gc
import os
from ConfigStore import UserConfig

from image_utils import (
    is_supported_image,
    post_process,
    build_output_path,
    save_np_image,
)

def create_cugan_upscaler(config: UserConfig):
    device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device("cpu")
    use_half = (device.type != "cpu")

    return RealWaifuUpScaler(scale=config.model_scale, weight_path=config.model_path, half=use_half, device=device)

def get_device_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.xpu.get_device_name(0)
    else:
        return "CPU"


#may load a folder, so don't use UserConfig.input_path
#this function is for individual image
def inference(img_path, upscaler, config: UserConfig): #inference
    with Image.open(img_path) as image:
        image_np = np.array(image.convert("RGB"))

    try:
        output_np = upscaler(image_np, tile_mode=config.tile_mode, cache_mode=config.cache_mode, alpha=config.alpha)
    except torch.OutOfMemoryError as e: #out of vram, fall back to cpu
        del e
        gc.collect()
        torch.cuda.empty_cache()

        upscalerCPU = RealWaifuUpScaler(scale=config.model_scale, weight_path=config.model_path, half=False, device='cpu')
        output_np = upscalerCPU(image_np, tile_mode=config.tile_mode, cache_mode=config.cache_mode, alpha=config.alpha)

    return output_np

def cugan_start(config: UserConfig, progress_callback=None):
    """
    Upscale a single image or every image in a folder and save the results.
    
    progress_callback(done, total): optional, called before each file starts.
 
    Returns -1 for an invalid input/output path, otherwise a dict:
        {"processed": int, "skipped": int, "errors": [(filename, message), ...], "outputs": [paths]}
    """
    if not config.input_path or not os.path.exists(config.input_path):  # invalid input path
        return -1
    if not config.output_folder:
        return -1
 
    if os.path.isdir(config.input_path):
        files = [os.path.join(config.input_path, f) for f in sorted(os.listdir(config.input_path))]
        files = [f for f in files if os.path.isfile(f)]
    else:
        files = [config.input_path]
 
    os.makedirs(config.output_folder, exist_ok=True)
 
    result = {"processed": 0, "skipped": 0, "errors": [], "outputs": []}
    try:
        upsca = create_cugan_upscaler(config=config)
        use_cpu_fallback = False
    except Exception as e:
        upsca = None
        use_cpu_fallback = True

    for i, full_path in enumerate(files):
        if progress_callback:
            progress_callback(i, len(files))

        name = os.path.basename(full_path)

        if config.output_ext == "as is":
            ext = os.path.splitext(full_path)[1]
        else:
            ext = config.output_ext

        filename = f"{config.output_file_prefix}{i}"
        save_path = build_output_path(full_path, config.output_folder, filename, ext)

        counter = 1
        # while (os.path.abspath(save_path) == os.path.abspath(full_path)): #alt: rename until no duplicate
        while os.path.exists(save_path):
            filename = f"{config.output_file_prefix}{i}_{counter}"
            save_path = build_output_path(full_path, config.output_folder, filename, ext)
            counter += 1

        try:
            if use_cpu_fallback:
                if upsca is None:
                    upsca = RealWaifuUpScaler(scale=config.model_scale, weight_path=config.model_path, half=False, device='cpu')
                img_out = inference(full_path, upsca, config=config)
            else:
                try:
                    img_out = inference(full_path, upsca, config=config)
                except torch.OutOfMemoryError:
                    # Fallback to CPU for all subsequent images
                    upsca = None
                    gc.collect() #unload
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    upsca = RealWaifuUpScaler(scale=config.model_scale, weight_path=config.model_path, half=False, device='cpu')
                    use_cpu_fallback = True
                    img_out = inference(full_path, upsca, config=config)
            # img_out = post_process(img_out, post_algorithm, post_factor)
            save_np_image(img_out, save_path)
            result["processed"] += 1
            result["outputs"].append(save_path)
        except Exception as e:
            result["errors"].append((name, str(e)))
 
    if progress_callback:
        progress_callback(len(files), len(files))
 
    return result



#tile_mode: 0-5, 0=no tiling, process whole image, use high vram, fast, 1=half crop, 2=recommened, 5=very low vram, slow

#cache_mode: 0=standard, fast if within vram, 1=compress cache data to 9 bit quant, can lead to rounding error, 2=no cache, slow but low vram

#alpha: start at 1, lower if output is too sharp or removing fine detail, increase to apply enhancement more heavy