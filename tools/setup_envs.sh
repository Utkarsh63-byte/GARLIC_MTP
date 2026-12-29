#!/bin/zsh
# Create the three Python environments of this reproduction (all inside repro_v2/envs).
#  garlic : Python 3.9.0 as in the released env.yml; packages pinned to env.yml where a macOS arm64 build exists.
#           CPU-only PyTorch 2.0.0 (this Mac has no NVIDIA GPU; env.yml pins the CUDA 11.8 build).
#  gdal   : only for preprocess/07 (utils/hexagon_grid.py imports osgeo); GDAL from conda-forge.
#  tools  : Python 3.11 for downloads, data generation, checks and the report (not used to run GARLIC).
set -x
V=/Users/utkarshpandey/Desktop/garlic_RL/repro_v2/envs
CONDA=/opt/anaconda3/bin/conda
$CONDA create -y -p $V/garlic --override-channels -c conda-forge python=3.9.0 pip
$V/garlic/bin/pip install --no-input \
  torch==2.0.0 numpy==1.24.2 pandas==1.5.3 scikit-learn==1.2.2 scipy==1.10.1 tensorboardX==2.2 \
  transformers==4.24.0 "tokenizers>=0.11.1,!=0.11.3,<0.14" huggingface_hub==0.10.1 protobuf==4.22.1 \
  texttable==1.6.4 geopandas==0.13.0 shapely==1.8.5.post1 pyproj==3.4.0 fiona==1.9.3 rtree==1.0.1 \
  matplotlib==3.7.1 networkx==2.8.4 pymysql==1.0.2 tqdm==4.65.0 pyyaml==6.0 requests==2.28.2
$CONDA create -y -p $V/gdal --override-channels -c conda-forge python=3.9 gdal=3.4 geopandas=0.13 shapely=1.8 pandas=1.5 numpy=1.24 matplotlib
$CONDA create -y -p $V/tools --override-channels -c conda-forge python=3.11 pandas pyarrow geopandas shapely pyproj \
  matplotlib scipy scikit-learn networkx requests pymupdf python-docx
echo ALL_DONE
