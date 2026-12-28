#!/usr/bin/env bash
# Downloads the public datasets. Needs a Kaggle token in .env
set -e
set -a; source .env; set +a
kaggle datasets download -d ismailpromus/skin-diseases-image-dataset
unzip -q skin-diseases-image-dataset.zip -d skin_data
mkdir -p extra_data && cd extra_data
kaggle datasets download -d shubhamgoel27/dermnet
unzip -q dermnet.zip -d dermnet
kaggle datasets download -d ahdasdwdasd/our-normal-skin
unzip -q our-normal-skin.zip -d our-normal-skin
