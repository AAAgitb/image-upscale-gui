import os


class UserConfig():
    input_path: os.PathLike[str] | None = None
    model_path: os.PathLike[str] | None = None

    model_scale: int = 2

    cache_mode: int = 0
    tile_mode: int = 2
    alpha: float = 1.0

    output_folder: os.PathLike[str] | None = None
    output_ext: str = ".png"
    output_file_prefix: str = "output_"


def value_debug():
    print(f"input path: {UserConfig.input_path}")
    print(f"model path: {UserConfig.model_path}")
    print(f"model scale: {UserConfig.model_scale}")

    print(f"cache mode: {UserConfig.cache_mode}")
    print(f"tile mode: {UserConfig.tile_mode}")
    print(f"alpha: {UserConfig.alpha}")

    print(f"output folder: {UserConfig.output_folder}")
    print(f"output extension: {UserConfig.output_ext}")
    print(f"output file prefix: {UserConfig.output_file_prefix}")
    