import argparse
import os
import re
import shlex
import sys
from pathlib import Path

import clip
import clip.clip as clip_loader
import torch
from PIL import Image


# to generate (input or)candidate texts (because this work is too long)
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def image_paths(path):
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Unsupported image file: {}".format(path))
        return [path]
    if path.is_dir():
        images = sorted(p for p in path.iterdir()
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError("No supported images in directory: {}".format(path))
        return images
    raise ValueError("Image file or directory does not exist: {}".format(path))


def filename_label(path):
    match = re.fullmatch(r"([a-z]+)_\d+", path.stem.lower())
    return match.group(1) if match and match.group(1) in CLASSES else None


def main():
    # parse args
    parser = argparse.ArgumentParser(description="CLIP CIFAR-10 zero-shot inference")
    parser.add_argument("--model", default="ViT-B/32", help="CLIP model name or checkpoint path")
    parser.add_argument("--image", required=True, help="Image file or directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    original_argv = getattr(sys, "orig_argv", None)
    command = original_argv if original_argv else [sys.executable] + sys.argv
    print("Working directory:", os.getcwd(), flush=True)
    print("Python executable:", sys.executable, flush=True)
    print("Command:", " ".join(shlex.quote(arg) for arg in command), flush=True)
    if original_argv is None:
        print("Note: Python interpreter flags and environment are not captured.", flush=True)
    else:
        print("Note: shell environment is not captured.", flush=True)
    print("Requested model:", args.model, flush=True)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --device cpu only if CPU inference is intended.")
        print("Device: cuda ({})".format(torch.cuda.get_device_name(torch.cuda.current_device())), flush=True)
    else:
        print("Device: cpu", flush=True)

    # load a img from inference folder
    images = image_paths(Path(args.image))

    # load our models
    model, preprocess = clip.load(args.model, device=args.device)
    if args.model in clip_loader._MODELS:
        model_file = os.path.join(
            os.path.expanduser("~/.cache/clip"),
            os.path.basename(clip_loader._MODELS[args.model]),
        )
    else:
        model_file = args.model
    print("Model file:", os.path.abspath(model_file), flush=True)

    # inference a class in candidate texts for input images. 
    model.eval()
    with torch.no_grad():
        # make candidate texts
        # templete:
        #          a photo of a CLASS
        text = clip.tokenize(["a photo of a {}".format(name) for name in CLASSES]).to(args.device)
        # transform candidate texts to embedding vectors in a text embedding
        text_features = model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        #
        for path in images:
            try:
                with Image.open(str(path)) as image:
                    # preprocess by using preprocess (is already given by CLIP code!)
                    image_tensor = preprocess(image).unsqueeze(0).to(args.device)
            except (OSError, ValueError) as error:
                raise ValueError("Could not read image {}: {}".format(path, error)) from error

            # transform the input image to an embedding vector like above. 
            image_features = model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # calculate the propabilities by using above the two kinds of embedding vectors.
            probabilities = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            # so find the closest pair, and get the text idx(corresponding to CLASSES) in pair.
            score, index = probabilities[0].max(dim=-1)
            label = filename_label(path)
            # print 
            print("{} | predicted: {} | score: {:.2%} | filename label: {}".format(
                path, CLASSES[index.item()], score.item(), label or "unknown"
            ), flush=True)


if __name__ == "__main__":
    main()
