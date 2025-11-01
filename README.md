# Image Comparison Utility
Batch compare folders of images and generate a similarity matrix

## Setup

python -m venv _venv

Windows:
_venv/scripts/activate.bat
Linux / Mac:
source _venv/bin/activate

pip install -r requirements.txt

## Basic use

python imgcmp.py --input-dir <folder-with-images>

For large batches, using --rescale <SIZE> or <WIDTHxHEIGHT> will speed up
processing at the cost of accuracy.

You can limit the number of images that are processed using --max-count <NUM>

Example for processing a batch of 2048 images in LAB color mode:
python imgcmp.py --input-dir <folder-with-images> --max-count 2048 --color-mode=LAB --rescale 128

Use --help for all options:
python imgcmp.py --help
